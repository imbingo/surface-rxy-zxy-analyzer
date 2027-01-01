"""测量结果判定：按规格上限逐项判定，任意一项不合格即整体不合格。"""

import math

from PyQt6.QtWidgets import (
    QCheckBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QGridLayout, QLabel, QVBoxLayout,
    QLineEdit, QTabWidget, QWidget, QMessageBox,
)

from .judgment_core import (
    JUDGMENT_ITEMS, ABSOLUTE_KEYS, VERDICT_TEXT, VERDICT_COLOR, _finite,
    normalize_judgment_spec, judge_measurements, judgment_lines, judgment_summary,
)


class JudgmentSpecDialog(QDialog):
    """勾选需要判定的指标并填写上限；未勾选的指标不参与判定。"""

    def __init__(self, parent=None, spec=None, single_config=None, *, initial_scope="single"):
        super().__init__(parent)
        self.setWindowTitle("判定规格")
        spec = normalize_judgment_spec(spec)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(18, 16, 18, 14)
        layout.setSpacing(10)
        note = QLabel("勾选需要判定的指标并填写上限。任意一项超出即判定不合格；\n"
                      "Rx/Ry 按绝对值判定，平行度按合成夹角判定。")
        note.setObjectName("mutedNote")
        layout.addWidget(note)
        self._single_rows = {}
        if single_config is not None:
            from .display_metrics import SINGLE_ITEMS, normalize_single_config
            config = normalize_single_config(single_config)
            tabs = QTabWidget()
            page = QWidget(); single_grid = QGridLayout(page)
            single_grid.addWidget(QLabel('显示 / 参与判定'), 0, 0)
            single_grid.addWidget(QLabel('规格上限（留空 = 不判定，0 为有效上限）'), 0, 1)
            for row, (key, label, unit) in enumerate(SINGLE_ITEMS, 1):
                check = QCheckBox(f'{label} ({unit})')
                check.setChecked(key in config['visible'])
                edit = QLineEdit('' if config['limits'][key] is None else str(config['limits'][key]))
                edit.setPlaceholderText('未设置')
                edit.setEnabled(check.isChecked()); check.toggled.connect(edit.setEnabled)
                single_grid.addWidget(check, row, 0); single_grid.addWidget(edit, row, 1)
                self._single_rows[key] = (check, edit)
            single_grid.addWidget(QLabel('跟随显示面型。3σ 使用总体标准差。P97/2 = (P98.5 − P1.5) / 2。'), len(SINGLE_ITEMS)+1, 0, 1, 2)
            tabs.addTab(page, '单层指标与规格')
            other = QWidget(); other_layout = QVBoxLayout(other)
            tabs.addTab(other, '膜厚 / 平行度 / 扩展规格')
            self.scope_tabs = tabs
            tabs.setCurrentIndex(0 if initial_scope == 'single' else 1)
            layout.addWidget(tabs)
        else:
            other_layout = layout
        grid = QGridLayout()
        grid.setHorizontalSpacing(12)
        grid.setVerticalSpacing(8)
        self._rows = {}
        for row, (key, label, unit, _scope) in enumerate(JUDGMENT_ITEMS):
            check = QCheckBox(label)
            spin = QDoubleSpinBox()
            spin.setRange(0.0, 1e7)
            spin.setDecimals(3)
            spin.setMinimumWidth(130)
            spin.setPrefix("≤ ")
            spin.setValue(spec[key] if spec[key] is not None else 0.0)
            check.setChecked(spec[key] is not None)
            spin.setEnabled(check.isChecked())
            check.toggled.connect(spin.setEnabled)
            unit_label = QLabel(unit)
            unit_label.setObjectName("mutedNote")
            grid.addWidget(check, row, 0)
            grid.addWidget(spin, row, 1)
            grid.addWidget(unit_label, row, 2)
            self._rows[key] = (check, spin)
        other_layout.addLayout(grid)
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def spec(self):
        return {key: (float(spin.value()) if check.isChecked() else None)
                for key, (check, spin) in self._rows.items()}

    def single_config(self):
        from .display_metrics import normalize_single_config
        limits = {}
        for key, (check, edit) in self._single_rows.items():
            text = edit.text().strip()
            if text and check.isChecked():
                try: limits[key] = float(text)
                except ValueError: raise ValueError('规格上限必须是数字或留空') from None
            else: limits[key] = None
        return normalize_single_config({'visible': [k for k,(c,e) in self._single_rows.items() if c.isChecked()], 'limits': limits})

    def accept(self):
        if self._single_rows:
            try: self.single_config()
            except ValueError as exc:
                QMessageBox.warning(self, '规格无效', str(exc)); return
        super().accept()
