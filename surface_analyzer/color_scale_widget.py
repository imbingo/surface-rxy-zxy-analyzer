"""Compact single-pill colorbar range & colormap control with floating popover."""

from __future__ import annotations

import math

import numpy as np
from matplotlib import colormaps
from PyQt6.QtCore import QPoint, QSize, Qt, pyqtSignal
from PyQt6.QtGui import QColor, QIcon, QImage, QPixmap
from PyQt6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from .rendering.settings import COLORMAP_OPTIONS, normalize_color_scale


_MODE_LABELS = {
    'auto': '自动',
    'global': '全局',
    'sigma3': '±3σ',
    'symmetric': '零对称',
    'custom': '自定义',
}

_CMAP_SHORT = {
    'turbo': 'Turbo',
    'viridis': 'Viridis',
    'coolwarm': '冷暖',
    'bwr': '蓝白红',
    'gray': '灰度',
}


def _cmap_pixmap(cmap_name: str, width: int = 20, height: int = 10) -> QPixmap:
    """Render a crisp horizontal gradient swatch from a Matplotlib colormap."""
    cmap = colormaps[cmap_name if cmap_name in dict(COLORMAP_OPTIONS) else 'turbo']
    samples = cmap(np.linspace(0.0, 1.0, max(2, width)))
    rgb = np.clip(samples[:, :3] * 255.0, 0, 255).astype(np.uint8)
    row = np.broadcast_to(rgb[None, :, :], (max(1, height), max(2, width), 3)).copy()
    image = QImage(row.data, row.shape[1], row.shape[0], row.shape[1] * 3, QImage.Format.Format_RGB888)
    return QPixmap.fromImage(image.copy())


def _fmt_compact(value: float) -> str:
    if not math.isfinite(value):
        return '--'
    return f'{value:.4g}'


def _parse_float(text: str):
    raw = str(text or '').strip()
    if not raw:
        return None
    try:
        value = float(raw)
    except ValueError:
        return None
    return value if math.isfinite(value) else None


class _ColorScalePopover(QFrame):
    """Lightweight popup for instant colorbar range & colormap editing."""

    def __init__(self, owner: 'ColorScaleButton'):
        super().__init__(owner, Qt.WindowType.Popup | Qt.WindowType.FramelessWindowHint)
        self.owner = owner
        self.setObjectName('colorScalePopover')
        self._build_ui()

    def _build_ui(self):
        root = QVBoxLayout(self)
        root.setContentsMargins(12, 10, 12, 10)
        root.setSpacing(8)

        # Header row
        top = QHBoxLayout()
        top.setSpacing(6)
        self.lbl_title = QLabel('色标设置')
        self.lbl_title.setStyleSheet('font-weight: 600; font-size: 12px;')
        top.addWidget(self.lbl_title)
        top.addStretch(1)
        self.btn_reset = QPushButton('复位默认')
        self.btn_reset.setFlat(True)
        self.btn_reset.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_reset.setStyleSheet('font-size: 11px; padding: 1px 4px;')
        self.btn_reset.clicked.connect(self._on_reset)
        top.addWidget(self.btn_reset)
        root.addLayout(top)

        # Row 1: Segmented mode buttons
        mode_row = QHBoxLayout()
        mode_row.setSpacing(4)
        self._mode_buttons = {}
        for mode in self.owner._modes:
            btn = QPushButton(_MODE_LABELS[mode])
            btn.setCheckable(True)
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.setFixedHeight(26)
            btn.clicked.connect(lambda checked=False, m=mode: self._on_mode_clicked(m))
            mode_row.addWidget(btn)
            self._mode_buttons[mode] = btn
        root.addLayout(mode_row)

        # Row 2a: Custom min/max editor
        self.custom_row = QWidget()
        cl = QHBoxLayout(self.custom_row)
        cl.setContentsMargins(0, 0, 0, 0)
        cl.setSpacing(5)
        self.edit_min = QLineEdit()
        self.edit_min.setPlaceholderText('下限')
        self.edit_min.setFixedHeight(26)
        self.edit_min.setFixedWidth(84)
        self.edit_max = QLineEdit()
        self.edit_max.setPlaceholderText('上限')
        self.edit_max.setFixedHeight(26)
        self.edit_max.setFixedWidth(84)
        self.lbl_custom_unit = QLabel('')
        self.lbl_custom_unit.setStyleSheet('font-size: 11px;')
        self.btn_apply_custom = QPushButton('应用')
        self.btn_apply_custom.setFixedHeight(26)
        self.btn_apply_custom.setCursor(Qt.CursorShape.PointingHandCursor)
        self.edit_min.returnPressed.connect(self._apply_custom)
        self.edit_max.returnPressed.connect(self._apply_custom)
        self.btn_apply_custom.clicked.connect(self._apply_custom)
        cl.addWidget(QLabel('范围'))
        cl.addWidget(self.edit_min)
        cl.addWidget(QLabel('~'))
        cl.addWidget(self.edit_max)
        cl.addWidget(self.lbl_custom_unit)
        cl.addStretch(1)
        cl.addWidget(self.btn_apply_custom)
        root.addWidget(self.custom_row)

        # Row 2b: Symmetric half-span editor
        self.sym_row = QWidget()
        sl = QHBoxLayout(self.sym_row)
        sl.setContentsMargins(0, 0, 0, 0)
        sl.setSpacing(5)
        self.edit_half = QLineEdit()
        self.edit_half.setPlaceholderText('自动')
        self.edit_half.setFixedHeight(26)
        self.edit_half.setFixedWidth(92)
        self.lbl_sym_unit = QLabel('')
        self.lbl_sym_unit.setStyleSheet('font-size: 11px;')
        self.btn_apply_sym = QPushButton('应用')
        self.btn_apply_sym.setFixedHeight(26)
        self.btn_apply_sym.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_auto_sym = QPushButton('自动')
        self.btn_auto_sym.setFixedHeight(26)
        self.btn_auto_sym.setCursor(Qt.CursorShape.PointingHandCursor)
        self.edit_half.returnPressed.connect(self._apply_symmetric)
        self.btn_apply_sym.clicked.connect(self._apply_symmetric)
        self.btn_auto_sym.clicked.connect(self._clear_symmetric_override)
        sl.addWidget(QLabel('对称 ±'))
        sl.addWidget(self.edit_half)
        sl.addWidget(self.lbl_sym_unit)
        sl.addStretch(1)
        sl.addWidget(self.btn_auto_sym)
        sl.addWidget(self.btn_apply_sym)
        root.addWidget(self.sym_row)

        # Row 2c: Compact current-range readout & inline error
        self.lbl_hint = QLabel('')
        self.lbl_hint.setStyleSheet('font-size: 11px;')
        root.addWidget(self.lbl_hint)

        # Row 3: Colormap chips
        cmap_title = QLabel('色带配色')
        cmap_title.setStyleSheet('font-size: 11px; font-weight: 500;')
        root.addWidget(cmap_title)

        cmap_row = QHBoxLayout()
        cmap_row.setSpacing(5)
        self._cmap_buttons = {}
        for key, _label in COLORMAP_OPTIONS:
            btn = QToolButton()
            btn.setCheckable(True)
            btn.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextUnderIcon)
            btn.setIcon(QIcon(_cmap_pixmap(key, 44, 10)))
            btn.setIconSize(QSize(44, 10))
            btn.setText(_CMAP_SHORT[key])
            btn.setFixedSize(56, 36)
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.clicked.connect(lambda checked=False, c=key: self._on_cmap_clicked(c))
            cmap_row.addWidget(btn)
            self._cmap_buttons[key] = btn
        root.addLayout(cmap_row)

        # Row 4 (main view only): XY filtered-points display mode
        self._filtered_buttons = {}
        self.filtered_section = QWidget()
        fl = QVBoxLayout(self.filtered_section)
        fl.setContentsMargins(0, 4, 0, 0)
        fl.setSpacing(4)
        filt_title = QLabel('XY 滤波剔除点显示')
        filt_title.setStyleSheet('font-size: 11px; font-weight: 500;')
        fl.addWidget(filt_title)
        filt_row = QHBoxLayout()
        filt_row.setSpacing(4)
        for fkey, flabel in (('dimmed', '灰显剔除点'), ('hide', '仅显示有效点'), ('raw', '原样混合')):
            btn = QPushButton(flabel)
            btn.setCheckable(True)
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.setFixedHeight(24)
            btn.clicked.connect(lambda checked=False, m=fkey: self._on_filtered_mode_clicked(m))
            filt_row.addWidget(btn)
            self._filtered_buttons[fkey] = btn
        fl.addLayout(filt_row)
        self.filtered_section.setVisible(bool(self.owner._allow_global))
        root.addWidget(self.filtered_section)

    def _apply_theme(self):
        from . import theme as ui_theme
        mgr = ui_theme.manager()
        dark = getattr(mgr, 'mode', getattr(mgr, 'preference', 'light')) == 'dark'
        if dark:
            bg, fg, muted, border, surface, accent, err = (
                '#1e242c', '#e6edf3', '#8b949e', '#30363d', '#28303a', '#3b82f6', '#f87171')
        else:
            bg, fg, muted, border, surface, accent, err = (
                '#ffffff', '#1f2937', '#64748b', '#d0d7de', '#f3f6fa', '#2563eb', '#dc2626')
        self._err_color = err
        self._muted_color = muted
        self.setStyleSheet(f'''
            QFrame#colorScalePopover {{
                background: {bg};
                border: 1px solid {border};
                border-radius: 10px;
                color: {fg};
            }}
            QLabel {{ color: {fg}; background: transparent; }}
            QLineEdit {{
                background: {surface};
                color: {fg};
                border: 1px solid {border};
                border-radius: 5px;
                padding: 2px 6px;
                font-size: 12px;
            }}
            QLineEdit:focus {{ border-color: {accent}; }}
            QPushButton {{
                background: {surface};
                color: {fg};
                border: 1px solid {border};
                border-radius: 6px;
                padding: 2px 8px;
                font-size: 12px;
            }}
            QPushButton:checked {{
                background: {accent};
                color: #ffffff;
                border-color: {accent};
                font-weight: 600;
            }}
            QPushButton:flat {{
                background: transparent;
                border: none;
                color: {muted};
            }}
            QPushButton:flat:hover {{ color: {accent}; }}
            QToolButton {{
                background: {surface};
                color: {fg};
                border: 1px solid {border};
                border-radius: 6px;
                font-size: 10px;
                padding: 3px 2px 2px 2px;
            }}
            QToolButton:checked {{
                border: 2px solid {accent};
                font-weight: 600;
            }}
        ''')

    def sync_from_owner(self):
        self._apply_theme()
        cfg = self.owner.config()
        mode = cfg['mode']
        for key, btn in self._mode_buttons.items():
            btn.setChecked(key == mode)
        for key, btn in self._cmap_buttons.items():
            btn.setChecked(key == cfg['cmap'])
        if getattr(self, '_filtered_buttons', None):
            fmode = getattr(self.owner, '_filtered_display_mode', 'dimmed')
            for key, btn in self._filtered_buttons.items():
                btn.setChecked(key == fmode)
            self.filtered_section.setVisible(bool(self.owner._allow_global))

        unit = self.owner._unit
        self.lbl_custom_unit.setText(unit)
        self.lbl_sym_unit.setText(unit)
        limits = self.owner._data_limits

        if mode == 'custom':
            lo = cfg['min'] if cfg['min'] is not None else (limits[0] if limits else None)
            hi = cfg['max'] if cfg['max'] is not None else (limits[1] if limits else None)
            self.edit_min.setText('' if lo is None else f'{lo:.6g}')
            self.edit_max.setText('' if hi is None else f'{hi:.6g}')
        elif mode == 'symmetric':
            span = cfg['half_span']
            if span is None and limits is not None:
                self.edit_half.setPlaceholderText(f'自动 ({_fmt_compact(max(abs(limits[0]), abs(limits[1])))})')
                self.edit_half.setText('')
            else:
                self.edit_half.setText('' if span is None else f'{span:.6g}')

        self.custom_row.setVisible(mode == 'custom')
        self.sym_row.setVisible(mode == 'symmetric')
        if limits is not None:
            unit_suffix = f' {unit}' if unit else ''
            self.lbl_hint.setStyleSheet(f'font-size: 11px; color: {self._muted_color};')
            self.lbl_hint.setText(f'当前数据范围：{_fmt_compact(limits[0])} ~ {_fmt_compact(limits[1])}{unit_suffix}')
        else:
            self.lbl_hint.setText('')
        self.adjustSize()

    def _on_mode_clicked(self, mode: str):
        cfg = self.owner.config()
        cfg['mode'] = mode
        if mode == 'custom' and (cfg['min'] is None or cfg['max'] is None) and self.owner._data_limits is not None:
            cfg['min'], cfg['max'] = float(self.owner._data_limits[0]), float(self.owner._data_limits[1])
        self.owner.set_config(cfg, emit=True)
        self.sync_from_owner()

    def _on_cmap_clicked(self, cmap: str):
        cfg = self.owner.config()
        cfg['cmap'] = cmap
        self.owner.set_config(cfg, emit=True)
        self.sync_from_owner()

    def _on_filtered_mode_clicked(self, mode: str):
        self.owner.set_filtered_display_mode(mode, emit=True)
        self.sync_from_owner()

    def _apply_custom(self):
        lo = _parse_float(self.edit_min.text())
        hi = _parse_float(self.edit_max.text())
        if lo is None or hi is None or lo >= hi:
            self.lbl_hint.setStyleSheet(f'font-size: 11px; color: {self._err_color};')
            self.lbl_hint.setText('请输入有效数值，且下限须小于上限')
            return
        cfg = self.owner.config()
        cfg['mode'] = 'custom'
        cfg['min'] = lo
        cfg['max'] = hi
        self.owner.set_config(cfg, emit=True)
        self.sync_from_owner()

    def _apply_symmetric(self):
        raw = self.edit_half.text().strip()
        if not raw:
            self._clear_symmetric_override()
            return
        span = _parse_float(raw)
        if span is None or span <= 0:
            self.lbl_hint.setStyleSheet(f'font-size: 11px; color: {self._err_color};')
            self.lbl_hint.setText('对称半宽必须为大于 0 的数值')
            return
        cfg = self.owner.config()
        cfg['mode'] = 'symmetric'
        cfg['half_span'] = span
        self.owner.set_config(cfg, emit=True)
        self.sync_from_owner()

    def _clear_symmetric_override(self):
        cfg = self.owner.config()
        cfg['mode'] = 'symmetric'
        cfg['half_span'] = None
        self.owner.set_config(cfg, emit=True)
        self.sync_from_owner()

    def _on_reset(self):
        self.owner.set_config(
            normalize_color_scale(None, default_cmap=self.owner._default_cmap), emit=True)
        self.sync_from_owner()


class ColorScaleButton(QToolButton):
    """Single compact pill button for colorbar range + colormap with QComboBox-compatible shim."""

    configChanged = pyqtSignal(dict)
    currentIndexChanged = pyqtSignal(int)
    filteredDisplayModeChanged = pyqtSignal(str)

    def __init__(self, parent=None, *, allow_global: bool = True, default_cmap: str = 'turbo'):
        super().__init__(parent)
        self._allow_global = bool(allow_global)
        self._filtered_display_mode = 'dimmed'
        self._default_cmap = default_cmap
        self._modes = (
            ('auto', 'global', 'sigma3', 'symmetric', 'custom')
            if allow_global else
            ('auto', 'sigma3', 'symmetric', 'custom')
        )
        self._config = normalize_color_scale(None, default_cmap=default_cmap)
        self._data_limits = None
        self._unit = ''
        self._popover = None

        self.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.setIconSize(QSize(18, 10))
        self.setFixedHeight(26)
        self.setMinimumWidth(104)
        self.setMaximumWidth(156)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self.clicked.connect(self.open_popover)
        self._refresh_button()

    def filtered_display_mode(self) -> str:
        return self._filtered_display_mode

    def set_filtered_display_mode(self, mode: str, *, emit: bool = False):
        mode = mode if mode in ('dimmed', 'hide', 'raw') else 'dimmed'
        if mode == self._filtered_display_mode:
            return
        self._filtered_display_mode = mode
        if emit:
            self.filteredDisplayModeChanged.emit(mode)

    # --- QComboBox compatibility shim for existing callers, Recipes, and tests ---
    def count(self) -> int:
        return len(self._modes)

    def findData(self, value) -> int:
        try:
            return self._modes.index(str(value))
        except ValueError:
            return -1

    def currentData(self):
        return self._config['mode']

    def currentIndex(self) -> int:
        return self.findData(self._config['mode'])

    def setCurrentIndex(self, index: int):
        if not 0 <= int(index) < len(self._modes):
            return
        mode = self._modes[int(index)]
        changed = mode != self._config['mode']
        self._config['mode'] = mode
        if mode == 'auto':
            self._config['min'] = None
            self._config['max'] = None
            self._config['half_span'] = None
        self._refresh_button()
        if changed and not self.signalsBlocked():
            self.configChanged.emit(self.config())
            self.currentIndexChanged.emit(int(index))

    # --- Rich color scale API ---
    def config(self) -> dict:
        return dict(self._config)

    def set_config(self, cfg, *, emit: bool = False):
        normalized = normalize_color_scale(cfg, default_cmap=self._default_cmap)
        if normalized['mode'] not in self._modes:
            normalized['mode'] = 'auto'
        changed = normalized != self._config
        self._config = normalized
        self._refresh_button()
        if emit and changed and not self.signalsBlocked():
            self.configChanged.emit(self.config())
            self.currentIndexChanged.emit(self.currentIndex())

    def reset_default(self, *, emit: bool = False):
        self.set_config(normalize_color_scale(None, default_cmap=self._default_cmap), emit=emit)

    def set_data_context(self, limits, unit: str = ''):
        """Update current data range and unit shown inside the popover."""
        if limits is not None and len(limits) == 2 and all(math.isfinite(float(v)) for v in limits):
            self._data_limits = (float(limits[0]), float(limits[1]))
        else:
            self._data_limits = None
        self._unit = str(unit or '').strip()

    def _refresh_button(self):
        cfg = self._config
        mode = cfg['mode']
        cmap = cfg['cmap']
        self.setIcon(QIcon(_cmap_pixmap(cmap, 18, 10)))
        if mode == 'custom' and cfg['min'] is not None and cfg['max'] is not None:
            label = f"{_fmt_compact(cfg['min'])}~{_fmt_compact(cfg['max'])}"
        elif mode == 'symmetric' and cfg['half_span'] is not None:
            label = f"±{_fmt_compact(cfg['half_span'])}"
        else:
            label = _MODE_LABELS.get(mode, '自动')
        self.setText(f' {label} ▾')
        self.setStyleSheet(
            'QToolButton { padding: 1px 7px; border-radius: 6px; }'
        )
        cmap_label = dict(COLORMAP_OPTIONS).get(cmap, cmap)
        self.setToolTip(
            f'色标设置：{label} · 色带 {cmap_label}\n'
            '点击弹出面板可切换范围模式（自动/±3σ/零对称/自定义）与色带；也可直接点击色条打开。'
        )

    def open_popover(self, global_pos: QPoint | None = None):
        if self._popover is None:
            self._popover = _ColorScalePopover(self)
        self._popover.sync_from_owner()
        self._popover.adjustSize()
        pos = global_pos if isinstance(global_pos, QPoint) else self.mapToGlobal(QPoint(0, self.height() + 3))
        screen = self.screen()
        if screen is not None:
            avail = screen.availableGeometry()
            pop_w, pop_h = self._popover.width(), self._popover.height()
            x = min(max(avail.left() + 6, pos.x()), avail.right() - pop_w - 6)
            y = pos.y()
            if y + pop_h > avail.bottom() - 6:
                y = max(avail.top() + 6, self.mapToGlobal(QPoint(0, 0)).y() - pop_h - 3)
            pos = QPoint(x, y)
        self._popover.move(pos)
        self._popover.show()
        self._popover.raise_()
