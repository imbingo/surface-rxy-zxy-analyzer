"""VIG automation dialog: default single-shot multi-material batch run + optional watch mode."""
from copy import deepcopy
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
from time import monotonic

from PyQt6.QtCore import QEvent, QLockFile, QObject, QTimer, QUrl, Qt
from PyQt6.QtGui import QDesktopServices
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QAbstractSpinBox,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from .composite_recipe import supported_suffixes, validate_single_snapshot
from .file_workspace import fingerprint, read_group
from .recipe_library import read_recipe
from .vig_automation import (
    ANGLE_ROLES,
    ANGLE_STAGES,
    DEFAULT_DISABLED_ROLES,
    DEFAULT_GAP_TOLERANCE_UM,
    KEYWORDS,
    LABELS,
    STAGES,
    VIG_STAGES,
    ZLOW_ROLES,
    candidates,
    changed_stages,
    checkpoint,
    checkpoint_stages,
    group_path,
    keyword_terms,
    matches_role,
    material_folder,
    parse_material_codes,
    read_state,
    recent_material_dirs,
    reports_current,
    resolve_candidate,
    stage_dependencies,
    thickness_recipe,
)


class StatusText(QPlainTextEdit):
    """Bound status content to its own viewport, without resizing the dialog."""

    def __init__(self, text='', parent=None):
        super().__init__(parent)
        self.setReadOnly(True)
        self.setTabChangesFocus(True)
        self.setMaximumBlockCount(256)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setMinimumSize(0, 0)
        self.setText(text)

    def setText(self, text):
        if text == self.toPlainText():
            return
        scrollbar = self.verticalScrollBar()
        position = scrollbar.value()
        self.setPlainText(text)
        scrollbar.setValue(position)

    def text(self):
        return self.toPlainText()


class StageProgress(QDialog):
    def __init__(self, parent, stage, cancel, *, steps=None, summary_header=''):
        super().__init__(parent)
        self.setWindowTitle('VIG自动化运行进度 · ' + stage)
        self.resize(700, 480 if steps else 400)
        self.started = monotonic()
        self.latest = '准备任务'
        self.cancel = cancel
        layout = QVBoxLayout(self)
        if summary_header:
            self.header_label = QLabel(summary_header)
            self.header_label.setWordWrap(True)
            self.header_label.setStyleSheet('font-weight: 600;')
            layout.addWidget(self.header_label)
        self.status = QLabel()
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        self.bar = QProgressBar()
        layout.addWidget(self.bar)
        self._icon_map = {
            'done': '✓ 已完成',
            'running': '▶ 执行中',
            'pending': '○ 待执行',
            'failed': '✕ 失败',
            'skipped': '— 已跳过',
        }
        self._steps = []
        self._step_index_by_key = {}
        self.step_list = None
        self.step_summary = None
        if steps:
            for item_spec in steps:
                if len(item_spec) == 3:
                    skey, label, st = item_spec
                else:
                    label, st = item_spec
                    skey = None
                if skey is not None:
                    self._step_index_by_key[skey] = len(self._steps)
                self._steps.append([skey, label, st])
            self.step_summary = QLabel()
            layout.addWidget(self.step_summary)
            self.step_list = QListWidget()
            self.step_list.setMaximumHeight(165)
            self.step_list.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
            self.step_list.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            layout.addWidget(self.step_list)
            self._render_steps()
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumBlockCount(500)
        layout.addWidget(self.log)
        self.button = QPushButton('取消计算')
        self.button.clicked.connect(self.reject)
        layout.addWidget(self.button)
        self.clock = QTimer(self)
        self.clock.timeout.connect(self.update_status)
        self.clock.start(1000)
        self.update_status()

    def _render_steps(self):
        if self.step_list is None or self.step_summary is None:
            return
        done_cnt = sum(1 for _, _, st in self._steps if st == 'done')
        rem_cnt = sum(1 for _, _, st in self._steps if st in ('running', 'pending'))
        total_active = sum(1 for _, _, st in self._steps if st != 'skipped')
        self.step_summary.setText(
            f'执行步骤清单（已完成 {done_cnt} / {total_active} 步 · 含当前剩余 {rem_cnt} 步）'
        )
        self.step_list.clear()
        running_item = None
        for idx, (_skey, label, st) in enumerate(self._steps, 1):
            badge = self._icon_map.get(st, st)
            item = QListWidgetItem(f'{idx}. [{badge}]  {label}')
            if st == 'running':
                font = item.font()
                font.setBold(True)
                item.setFont(font)
                running_item = item
            self.step_list.addItem(item)
        if running_item is not None:
            self.step_list.scrollToItem(running_item)

    def update_status(self):
        elapsed = int(monotonic() - self.started)
        self.status.setText(f'{self.latest} · 已运行 {elapsed // 60:02d}:{elapsed % 60:02d}')

    def report(self, value, message):
        self.bar.setValue(max(self.bar.value(), value))
        display_msg = str(message)
        if display_msg.startswith('__STAGE__:'):
            parts = display_msg.split(':', 3)
            if len(parts) == 4:
                _, skey, st, human_text = parts
                display_msg = human_text
                idx = self._step_index_by_key.get(skey)
                if idx is not None and idx < len(self._steps):
                    self._steps[idx][2] = st
                    self._render_steps()
        if display_msg != self.latest:
            self.latest = display_msg
            self.log.appendPlainText(display_msg)
        self.update_status()

    def finish(self, message, failed):
        self.clock.stop()
        if failed:
            self.log.appendPlainText(f'失败阶段：{self.latest}\n{message}')
            self.status.setText('本次运行失败')
            self.cancel = None
            self.button.setEnabled(True)
            self.button.setText('关闭')
        else:
            self.deleteLater()
            self.accept()

    def reject(self):
        if self.cancel is None:
            self.deleteLater()
            super().reject()
        elif self.button.isEnabled():
            self.button.setEnabled(False)
            self.log.appendPlainText('已请求取消，正在等待当前操作退出。')
            self.cancel()


class _NoWheelFilter(QObject):
    """Block accidental mouse-wheel parameter changes on combo/spin boxes inside dialogs."""

    def eventFilter(self, obj, event):
        if event.type() == QEvent.Type.Wheel:
            event.ignore()
            return True
        return False


class VigAutomationDialog(QDialog):
    def __init__(self, owner):
        super().__init__(owner)
        self.owner = owner
        self.settings = owner.settings
        self._no_wheel_filter = _NoWheelFilter(self)
        self.setWindowTitle('VIG自动化')
        self.setMinimumSize(760, 560)
        available = self.screen().availableGeometry()
        self.resize(
            min(1100, max(760, available.width() - 60)),
            min(720, max(560, available.height() - 70)),
        )
        self.timer = QTimer(self)
        self.timer.setInterval(2000)
        self.timer.timeout.connect(self.scan)
        self.folder = self.lock = None
        self.busy = False
        self.running = False
        self.stamps = {}
        self.choices = {}
        self.failed_stages = {}
        self.material_queue = []
        self.material_index = 0
        self.material_summaries = []
        self._missing_recipes = {}
        self.keywords = {k: self.settings.value('vig_auto/keyword_' + k, v) for k, v in KEYWORDS.items()}
        self.enabled_roles = {
            k: str(self.settings.value(
                'vig_auto/enabled_' + k,
                'false' if k in DEFAULT_DISABLED_ROLES else 'true',
            )).lower() != 'false'
            for k in KEYWORDS
        }
        self.role_recipe_paths = {
            k: str(self.settings.value('vig_auto/role_recipe_' + k, '') or '').strip()
            for k in KEYWORDS
        }
        self.role_recipes = {}
        self.registration_mode_value = str(self.settings.value('vig_auto/registration_mode', 'none') or 'none')

        layout = QVBoxLayout(self)
        form = QFormLayout()
        layout.addLayout(form)

        root_row = QHBoxLayout()
        self.root = QLineEdit(self.settings.value('vig_auto/root', ''))
        browse = self.browse = QPushButton('浏览…')
        browse.clicked.connect(self.pick_root)
        root_row.addWidget(self.root)
        root_row.addWidget(browse)
        form.addRow('监控目录', root_row)

        code_row = QHBoxLayout()
        self.code = QLineEdit(self.settings.value('vig_auto/code', ''))
        self.code.setPlaceholderText('单个或多个物料编码（逗号分隔，如 A017, A018）')
        self.pick_recent_btn = QPushButton('选择最近物料…')
        self.pick_recent_btn.setToolTip('仅列出监控目录下最近修改的子目录供勾选，不遍历历史目录')
        self.pick_recent_btn.clicked.connect(self.pick_recent_materials)
        code_row.addWidget(self.code, 1)
        code_row.addWidget(self.pick_recent_btn)
        form.addRow('物料编码', code_row)

        self.sections = QTabWidget()
        layout.addWidget(self.sections, 1)

        run_page = QWidget()
        run_layout = QVBoxLayout(run_page)
        run_layout.setContentsMargins(0, 8, 0, 0)
        self.sections.addTab(run_page, '文件匹配与进度')

        settings_scroll = QScrollArea()
        settings_scroll.setWidgetResizable(True)
        settings_scroll.setFrameShape(QFrame.Shape.NoFrame)
        settings_page = QWidget()
        settings_form = QFormLayout(settings_page)
        settings_scroll.setWidget(settings_page)
        self.sections.addTab(settings_scroll, '扫描设置')

        # --- Recipe selectors (persisted to QSettings with missing-file protection) ---
        self.recipes = {}
        self.recipe_browse_buttons = []
        library = owner._recipe_library()
        recipes, _ = library.entries()
        self.angle_selectors = {}
        recipe_tabs = QTabWidget()
        settings_form.addRow(recipe_tabs)
        for title, selectors, roles, is_angle in (
            ('两层 / 三层膜厚', self.recipes, STAGES, False),
            ('四层膜厚 Rx/Ry', self.angle_selectors, ANGLE_ROLES, True),
        ):
            page = QWidget()
            recipe_form = QFormLayout(page)
            recipe_tabs.addTab(page, title)
            for role in roles:
                combo = QComboBox()
                combo.addItem('直接拟合' if is_angle else '直接相减', None)
                kind = '单层 Recipe' if is_angle else '膜厚组合 Recipe'
                for entry in recipes:
                    if entry['kind'] == kind:
                        combo.addItem(entry['name'], str(entry['path']))
                combo.setMinimumContentsLength(16)
                combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
                self._restore_recipe_selection(combo, role, is_angle)
                combo.currentIndexChanged.connect(
                    lambda _idx, r=role, c=combo, a=is_angle: self._persist_recipe_selection(r, c, a)
                )
                selectors[role] = combo
                browse_recipe = QPushButton('打开 Recipe…')
                browse_recipe.clicked.connect(
                    lambda checked=False, selector=combo, angle=is_angle: self.open_recipe_file(selector, angle)
                )
                self.recipe_browse_buttons.append(browse_recipe)
                recipe_row = QHBoxLayout()
                recipe_row.addWidget(combo, 1)
                recipe_row.addWidget(browse_recipe)
                recipe_form.addRow(LABELS[role], recipe_row)

        # --- VIG electrode & tolerance settings (co-located inside dialog, persisted) ---
        default_mid, default_low, default_tol = self._default_vig_values()
        vig_row = QHBoxLayout()
        self.vig_mid_um = QDoubleSpinBox()
        self.vig_mid_um.setDecimals(3)
        self.vig_mid_um.setRange(0.0, 100000.0)
        self.vig_mid_um.setSuffix(' µm')
        self.vig_mid_um.setValue(self.settings.value('vig_auto/vig_mid_um', default_mid, type=float))
        self.vig_low_um = QDoubleSpinBox()
        self.vig_low_um.setDecimals(3)
        self.vig_low_um.setRange(0.0, 100000.0)
        self.vig_low_um.setSuffix(' µm')
        self.vig_low_um.setValue(self.settings.value('vig_auto/vig_low_um', default_low, type=float))
        self.vig_tol_mm = QDoubleSpinBox()
        self.vig_tol_mm.setDecimals(4)
        self.vig_tol_mm.setRange(0.0001, 100.0)
        self.vig_tol_mm.setSingleStep(0.005)
        self.vig_tol_mm.setSuffix(' mm')
        self.vig_tol_mm.setValue(self.settings.value('vig_auto/vig_tol_mm', default_tol, type=float))
        vig_row.addWidget(QLabel('mid'))
        vig_row.addWidget(self.vig_mid_um)
        vig_row.addWidget(QLabel('low'))
        vig_row.addWidget(self.vig_low_um)
        vig_row.addWidget(QLabel('XY 容差'))
        vig_row.addWidget(self.vig_tol_mm)
        settings_form.addRow('VIG 固定厚度与容差', vig_row)

        # --- Direct-mode import settings (explicit & persisted, no silent single-layer leakage) ---
        direct_row = QHBoxLayout()
        self.direct_x_unit = QComboBox()
        self.direct_y_unit = QComboBox()
        self.direct_z_unit = QComboBox()
        for combo, axis in ((self.direct_x_unit, 'x'), (self.direct_y_unit, 'y'), (self.direct_z_unit, 'z')):
            for unit in ('mm', 'µm', 'nm'):
                combo.addItem(unit, unit)
            saved_unit = str(self.settings.value(f'vig_auto/direct_{axis}_unit', 'mm') or 'mm')
            idx = combo.findData(saved_unit)
            if idx >= 0:
                combo.setCurrentIndex(idx)
        self.direct_delimiter = QComboBox()
        for label, val in (('自动', ''), ('逗号 (,)', ','), ('制表符', '\t'), ('空格', ' ')):
            self.direct_delimiter.addItem(label, val)
        saved_delim = str(self.settings.value('vig_auto/direct_delimiter', '') or '')
        didx = self.direct_delimiter.findData(saved_delim)
        if didx >= 0:
            self.direct_delimiter.setCurrentIndex(didx)
        self.direct_encoding = QComboBox()
        for label, val in (('自动', ''), ('UTF-8', 'utf-8'), ('UTF-8-SIG', 'utf-8-sig'), ('GBK', 'gbk')):
            self.direct_encoding.addItem(label, val)
        saved_enc = str(self.settings.value('vig_auto/direct_encoding', '') or '')
        eidx = self.direct_encoding.findData(saved_enc)
        if eidx >= 0:
            self.direct_encoding.setCurrentIndex(eidx)
        direct_row.addWidget(QLabel('X'))
        direct_row.addWidget(self.direct_x_unit)
        direct_row.addWidget(QLabel('Y'))
        direct_row.addWidget(self.direct_y_unit)
        direct_row.addWidget(QLabel('Z'))
        direct_row.addWidget(self.direct_z_unit)
        direct_row.addWidget(QLabel('分隔符'))
        direct_row.addWidget(self.direct_delimiter)
        direct_row.addWidget(QLabel('编码'))
        direct_row.addWidget(self.direct_encoding)
        settings_form.addRow('直接模式导入设置', direct_row)

        self.zero_xy = QCheckBox('各层有效扫描点集 XY 中心归零')
        self.zero_xy.setChecked(self.settings.value('vig_auto/zero_xy', False, type=bool))
        self.zero_xy.setToolTip('列映射后按完整有效扫描点集的 XY 包围盒中心归零，再应用 Recipe ROI、删点和滤波。')
        settings_form.addRow(self.zero_xy)

        self.gap_tolerance = QDoubleSpinBox()
        self.gap_tolerance.setDecimals(3)
        self.gap_tolerance.setRange(0.001, 10000)
        self.gap_tolerance.setSingleStep(0.1)
        self.gap_tolerance.setSuffix(' µm')
        self.gap_tolerance.setValue(
            self.settings.value('vig_auto/gap_tolerance_um', DEFAULT_GAP_TOLERANCE_UM, type=float)
        )
        settings_form.addRow('膜厚 XY 匹配容差（单层/直接）', self.gap_tolerance)

        self.registration_mode = QComboBox()
        self.registration_mode.addItem('不配准（直接按 XY 配对，默认）', 'none')
        self.registration_mode.addItem('自动 XY 配准（对齐微小平移）', 'auto')
        ridx = self.registration_mode.findData(self.registration_mode_value)
        if ridx >= 0:
            self.registration_mode.setCurrentIndex(ridx)
        settings_form.addRow('膜厚配准方式（单层/直接）', self.registration_mode)

        self.candidate_policy = QComboBox()
        self.candidate_policy.addItem('人工确认（默认）', 'ask')
        self.candidate_policy.addItem('自动选最新修改时间', 'latest')
        self.candidate_policy.addItem('优先匹配含「复测」（否则最新）', 'retest')
        saved_policy = str(self.settings.value('vig_auto/candidate_policy', 'ask') or 'ask')
        pidx = self.candidate_policy.findData(saved_policy)
        if pidx >= 0:
            self.candidate_policy.setCurrentIndex(pidx)
        settings_form.addRow('多候选文件策略', self.candidate_policy)

        self.watch_mode = QCheckBox('持续监控模式（每 2 秒自动轮询新文件；默认关闭即单次集中算）')
        self.watch_mode.setChecked(self.settings.value('vig_auto/watch_mode', False, type=bool))
        settings_form.addRow('运行模式', self.watch_mode)

        self.rules = QPushButton('配置角色勾选、关键词与单层 Recipe…')
        self.rules.clicked.connect(self.edit_keywords)
        settings_form.addRow('文件角色与单层配方', self.rules)

        # --- Run Page (File Matching + Stage Progress) ---
        self.splitter = QSplitter(Qt.Orientation.Horizontal)
        self.splitter.setChildrenCollapsible(False)
        run_layout.addWidget(self.splitter, 1)

        files = QWidget()
        files.setMinimumWidth(350)
        files_layout = QVBoxLayout(files)
        files_layout.setContentsMargins(0, 0, 8, 0)
        files_layout.addWidget(QLabel('文件匹配 · 束区内 / 束区外'))
        self.splitter.addWidget(files)

        stages = QWidget()
        stages.setMinimumWidth(220)
        stages_layout = QVBoxLayout(stages)
        stages_layout.setContentsMargins(8, 0, 0, 0)
        stages_layout.addWidget(QLabel('阶段进度'))
        self.splitter.addWidget(stages)
        self.splitter.setStretchFactor(0, 3)
        self.splitter.setStretchFactor(1, 2)
        self.splitter.setSizes([660, 360])

        self.table = QTableWidget(len(KEYWORDS), 3)
        self.table.setAccessibleName('VIG文件匹配列表')
        self.table.setHorizontalHeaderLabels(['文件角色', '匹配文件', '状态'])
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        self.table.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        self.table.setMinimumHeight(230)
        self.table.setWordWrap(False)
        self.table.setTextElideMode(Qt.TextElideMode.ElideMiddle)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setAlternatingRowColors(True)
        self.table.setVerticalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.table.verticalHeader().setDefaultSectionSize(29)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.verticalHeader().hide()
        for i, k in enumerate(KEYWORDS):
            self.table.setItem(i, 0, QTableWidgetItem(LABELS[k]))
            self.table.setItem(i, 1, QTableWidgetItem('尚未扫描'))
            self.table.setItem(i, 2, QTableWidgetItem('等待扫描'))
        files_layout.addWidget(self.table, 1)

        self.vig_label = QLabel()
        self.vig_label.setWordWrap(True)
        self.vig_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.vig_label.setMaximumHeight(72)
        stages_layout.addWidget(self.vig_label)

        self.progress = StatusText(
            '点击「开始计算」后，将自动扫描并集中算完当前物料所有已到齐的可算阶段。\n\n'
            '如需持续监听新文件，可在「扫描设置」中勾选持续监控模式。'
        )
        self.progress.setAccessibleName('VIG阶段进度')
        stages_layout.addWidget(self.progress, 1)

        self.notice = StatusText('扫描所选物料目录及各级子目录，自动跳过「分析结果」。')
        self.notice.setAccessibleName('VIG扫描状态')
        self.notice.setFixedHeight(54)
        self.notice.setFrameShape(QFrame.Shape.NoFrame)
        layout.addWidget(self.notice)

        actions = QHBoxLayout()
        self.view = QPushButton('查看两层膜厚')
        self.view.clicked.connect(self.view_gap)
        self.view.setEnabled(False)
        self.open_workspace = QPushButton('打开完整工作组')
        self.open_workspace.clicked.connect(self.open_full_workspace)
        self.open_workspace.setEnabled(False)
        self.open_output = QPushButton('打开结果目录')
        self.open_output.clicked.connect(
            lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(str(group_path(self.folder).parent)))
        )
        self.open_output.setEnabled(False)
        self.retry_failed = QPushButton('重试失败阶段')
        self.retry_failed.clicked.connect(self.retry_failed_stages)
        self.retry_failed.setEnabled(False)
        self.start = QPushButton('开始计算')
        self.start.setObjectName('accentBtn')
        self.start.clicked.connect(self.toggle)

        actions.addWidget(self.view)
        actions.addWidget(self.open_workspace)
        actions.addWidget(self.open_output)
        actions.addWidget(self.retry_failed)
        actions.addStretch()
        actions.addWidget(self.start)
        layout.addLayout(actions)

        for widget in self.findChildren((QComboBox, QAbstractSpinBox)):
            widget.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
            widget.installEventFilter(self._no_wheel_filter)

        if self._missing_recipes:
            missing_names = '、'.join(LABELS[r] for r in self._missing_recipes)
            self.notice.setText(
                f'注意：已保存的 Recipe 路径失效（{missing_names}），请在「扫描设置」中重新选择或手动切回直接模式。'
            )

    def _recipe_setting_key(self, role, is_angle):
        return f'vig_auto/{"angle_recipe" if is_angle else "recipe"}_{role}'

    def _restore_recipe_selection(self, combo, role, is_angle):
        saved = str(self.settings.value(self._recipe_setting_key(role, is_angle), '') or '').strip()
        if not saved:
            return
        idx = combo.findData(saved)
        if idx >= 0:
            combo.setCurrentIndex(idx)
            return
        path = Path(saved)
        if path.is_file():
            try:
                recipe = read_recipe(str(path))
                (validate_single_snapshot if is_angle else thickness_recipe)(recipe)
                combo.addItem(recipe['name'], str(path))
                combo.setCurrentIndex(combo.count() - 1)
                return
            except (OSError, ValueError):
                pass
        # Never silently fall back to direct mode when a previously saved Recipe path is missing/invalid.
        self._missing_recipes[role] = saved
        combo.addItem(f'⚠ 失效 Recipe：{path.name}', saved)
        combo.setCurrentIndex(combo.count() - 1)

    def _persist_recipe_selection(self, role, combo, is_angle):
        value = combo.currentData() or ''
        self.settings.setValue(self._recipe_setting_key(role, is_angle), str(value))
        if not value or (Path(str(value)).is_file() and role in self._missing_recipes):
            self._missing_recipes.pop(role, None)

    def _default_vig_values(self):
        try:
            module = self.owner._vig_composite_module()
            return (
                float(module.thickness_spins['mid'].value()),
                float(module.thickness_spins['low'].value()),
                float(module.tolerance_spin.value()),
            )
        except Exception:
            return 150.0, 150.0, 0.01

    def _build_direct_reader(self):
        units = {
            'x_unit': str(self.direct_x_unit.currentData() or 'mm'),
            'y_unit': str(self.direct_y_unit.currentData() or 'mm'),
            'z_unit': str(self.direct_z_unit.currentData() or 'mm'),
        }
        input_cfg = {}
        delim = str(self.direct_delimiter.currentData() or '')
        enc = str(self.direct_encoding.currentData() or '')
        if delim:
            input_cfg['delimiter'] = delim
        if enc:
            input_cfg['encoding'] = enc
        return {
            'input': input_cfg,
            'units': units,
            'large_file': {'auto_sample': False, 'mode': 'full'},
        }

    def _settings_controls(self):
        return (
            self.browse,
            self.pick_recent_btn,
            self.rules,
            self.gap_tolerance,
            self.zero_xy,
            self.watch_mode,
            self.candidate_policy,
            self.vig_mid_um,
            self.vig_low_um,
            self.vig_tol_mm,
            self.direct_x_unit,
            self.direct_y_unit,
            self.direct_z_unit,
            self.direct_delimiter,
            self.direct_encoding,
            *self.recipes.values(),
            *self.angle_selectors.values(),
            *self.recipe_browse_buttons,
        )

    def open_recipe_file(self, selector, angle=False):
        parent = selector.window() if selector is not None else self
        path, _ = QFileDialog.getOpenFileName(
            parent, '打开单层 Recipe' if angle else '打开膜厚组合 Recipe', '', 'Recipe (*.json)'
        )
        if not path:
            return
        try:
            recipe = read_recipe(path)
            (validate_single_snapshot if angle else thickness_recipe)(recipe)
        except Exception as error:
            QMessageBox.warning(parent, '无法使用该 Recipe', str(error))
            return
        label = str(
            recipe.get('name')
            or recipe.get('recipe_name')
            or (recipe.get('meta') or {}).get('name')
            or Path(path).stem
        ).strip() or Path(path).stem
        index = selector.findData(path)
        if index < 0:
            selector.addItem(label, path)
            index = selector.count() - 1
        selector.setCurrentIndex(index)

    def pick_root(self):
        value = QFileDialog.getExistingDirectory(self, '选择监控目录', self.root.text())
        if value:
            self.root.setText(value)

    def pick_recent_materials(self):
        root = self.root.text().strip()
        if not root or not Path(root).is_dir():
            QMessageBox.information(self, '选择最近物料', '请先选择有效的监控目录。')
            return
        recent = recent_material_dirs(root, limit=15)
        if not recent:
            QMessageBox.information(self, '选择最近物料', '监控目录下暂未发现物料子目录。')
            return
        dlg = QDialog(self)
        dlg.setWindowTitle('选择最近在制物料（仅列最近修改的 15 个目录）')
        dlg.resize(420, 380)
        vbox = QVBoxLayout(dlg)
        vbox.addWidget(QLabel('勾选本次需要集中计算的物料目录（不会扫描未勾选的历史目录）：'))
        lst = QListWidget()
        existing = set(parse_material_codes(self.code.text()))
        for name, mtime in recent:
            ts = datetime.fromtimestamp(mtime).strftime('%Y-%m-%d %H:%M')
            item = QListWidgetItem(f'{name}   （更新于 {ts}）')
            item.setData(Qt.ItemDataRole.UserRole, name)
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(Qt.CheckState.Checked if name in existing else Qt.CheckState.Unchecked)
            lst.addItem(item)
        vbox.addWidget(lst, 1)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(dlg.accept)
        buttons.rejected.connect(dlg.reject)
        vbox.addWidget(buttons)
        if dlg.exec():
            chosen = [
                lst.item(i).data(Qt.ItemDataRole.UserRole)
                for i in range(lst.count())
                if lst.item(i).checkState() == Qt.CheckState.Checked
            ]
            if chosen:
                self.code.setText(', '.join(chosen))

    def edit_keywords(self):
        dlg = QDialog(self)
        dlg.setWindowTitle('文件名关键词')
        dlg.resize(760, 620)
        root_layout = QVBoxLayout(dlg)
        note = QLabel(
            '勾选需要参与扫描与计算的文件角色（取消勾选的角色及其依赖阶段会自动跳过，提速运行）。\n'
            '可为每个角色独立指定单层 Recipe（兼容白光/菲索/共聚焦/三坐标不同导入策略）；留空则沿用直接模式。\n'
            'z_low 默认不勾选：勾选并匹配到文件时优先用该文件（大点云自动包络盒预裁剪配对），否则自动回退三层 Z-Down。'
        )
        note.setWordWrap(True)
        root_layout.addWidget(note)

        quick_row = QHBoxLayout()
        btn_common = QPushButton('全选常用')
        btn_all = QPushButton('全选含 z_low')
        btn_in = QPushButton('仅束区内')
        btn_out = QPushButton('仅束区外')
        quick_row.addWidget(QLabel('快捷勾选：'))
        quick_row.addWidget(btn_common)
        quick_row.addWidget(btn_all)
        quick_row.addWidget(btn_in)
        quick_row.addWidget(btn_out)
        quick_row.addStretch()
        root_layout.addLayout(quick_row)

        single_recipes = []
        try:
            entries, _ = self.owner._recipe_library().entries()
            for item in entries:
                if item.get('kind') == '单层 Recipe':
                    single_recipes.append((item.get('name') or Path(item['path']).stem, str(item['path'])))
        except Exception:
            single_recipes = []

        scroll = QScrollArea(dlg)
        scroll.setWidgetResizable(True)
        container = QWidget()
        form = QFormLayout(container)
        scroll.setWidget(container)
        root_layout.addWidget(scroll, 1)

        checks = {}
        fields = {}
        recipe_boxes = {}
        for role, kw in self.keywords.items():
            cb = QCheckBox(LABELS[role])
            cb.setChecked(self.enabled_roles.get(role, role not in DEFAULT_DISABLED_ROLES))
            edit = QLineEdit(kw)
            edit.setPlaceholderText('空格分隔关键词')
            edit.setEnabled(cb.isChecked())

            combo = QComboBox()
            combo.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
            combo.installEventFilter(self._no_wheel_filter)
            combo.addItem('直接模式 / 跟随阶段默认', '')
            for rname, rpath in single_recipes:
                combo.addItem(rname, rpath)
            saved_path = self.role_recipe_paths.get(role, '')
            if saved_path:
                idx = combo.findData(saved_path)
                if idx < 0:
                    combo.addItem(f'{Path(saved_path).stem} (已保存)', saved_path)
                    idx = combo.count() - 1
                combo.setCurrentIndex(idx)
            combo.setEnabled(cb.isChecked())

            browse_btn = QPushButton('浏览…')
            browse_btn.setToolTip('从磁盘选择单层 Recipe (.json)')
            browse_btn.setEnabled(cb.isChecked())
            browse_btn.clicked.connect(lambda _=False, c=combo: self.open_recipe_file(c, True))

            def _toggle_row(checked, e=edit, c=combo, b=browse_btn):
                e.setEnabled(checked)
                c.setEnabled(checked)
                b.setEnabled(checked)

            cb.toggled.connect(_toggle_row)
            row_w = QWidget()
            row_l = QHBoxLayout(row_w)
            row_l.setContentsMargins(0, 0, 0, 0)
            row_l.setSpacing(6)
            row_l.addWidget(edit, 2)
            row_l.addWidget(combo, 3)
            row_l.addWidget(browse_btn, 0)
            checks[role] = cb
            fields[role] = edit
            recipe_boxes[role] = combo
            form.addRow(cb, row_w)

        btn_common.clicked.connect(lambda: [cb.setChecked(r not in DEFAULT_DISABLED_ROLES) for r, cb in checks.items()])
        btn_all.clicked.connect(lambda: [cb.setChecked(True) for cb in checks.values()])
        btn_in.clicked.connect(
            lambda: [cb.setChecked((not r.endswith('_pre')) and (r not in DEFAULT_DISABLED_ROLES)) for r, cb in checks.items()]
        )
        btn_out.clicked.connect(
            lambda: [cb.setChecked(r.endswith('_pre') and (r not in DEFAULT_DISABLED_ROLES)) for r, cb in checks.items()]
        )

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(dlg.accept)
        buttons.rejected.connect(dlg.reject)
        root_layout.addWidget(buttons)
        if dlg.exec():
            enabled = {k: cb.isChecked() for k, cb in checks.items()}
            values = {k: v.text().strip() for k, v in fields.items()}
            enabled_values = {k: v for k, v in values.items() if enabled[k]}
            if enabled_values and (
                not all(keyword_terms(v) for v in enabled_values.values())
                or len({keyword_terms(v) for v in enabled_values.values()}) != len(enabled_values)
            ):
                QMessageBox.warning(
                    self, '关键词', '请为已勾选的角色填写非空且不同的关键词组合；仅调整词序、空格或大小写不算不同。'
                )
                return
            self.enabled_roles = enabled
            for k, flag in enabled.items():
                self.settings.setValue('vig_auto/enabled_' + k, 'true' if flag else 'false')
            for k, v in values.items():
                if v:
                    self.keywords[k] = v
                    self.settings.setValue('vig_auto/keyword_' + k, v)
            for k, combo in recipe_boxes.items():
                rpath = str(combo.currentData() or '').strip()
                self.role_recipe_paths[k] = rpath
                self.settings.setValue('vig_auto/role_recipe_' + k, rpath)
            for row, role in enumerate(KEYWORDS):
                if not self.enabled_roles.get(role, True):
                    self.table.setItem(row, 1, QTableWidgetItem('—'))
                    self.table.setItem(row, 2, QTableWidgetItem('已停用（未勾选）'))

    def _validate_and_load_settings(self):
        root = self.root.text().strip()
        if not root or not Path(root).is_dir():
            raise ValueError('请选择已有监控目录。')
        codes = parse_material_codes(self.code.text())
        if not codes:
            raise ValueError('请输入至少一个物料编码，或点击「选择最近物料…」。')
        folders = [material_folder(Path(root).resolve(), code) for code in codes]

        self.gap_tolerance_mm = self.gap_tolerance.value() / 1000.0
        self.settings.setValue('vig_auto/gap_tolerance_um', self.gap_tolerance.value())

        self.plans = {}
        for stage, box in self.recipes.items():
            value = box.currentData()
            self.settings.setValue(self._recipe_setting_key(stage, False), str(value or ''))
            stage_active = all(self.enabled_roles.get(r, True) for r in stage_dependencies(stage))
            if value and stage_active:
                if not Path(str(value)).is_file():
                    raise ValueError(
                        f'{LABELS[stage]} 所选 Recipe 文件已失效：{value}\n'
                        '请重新选择有效 Recipe，或显式切换为「直接相减」后再运行。'
                    )
                self.plans[stage] = thickness_recipe(read_recipe(str(value)))
            else:
                self.plans[stage] = None

        self.angle_recipes = {}
        for role, box in self.angle_selectors.items():
            value = box.currentData()
            self.settings.setValue(self._recipe_setting_key(role, True), str(value or ''))
            if value and self.enabled_roles.get(role, True):
                if not Path(str(value)).is_file():
                    raise ValueError(
                        f'{LABELS[role]} 所选单层 Recipe 文件已失效：{value}\n'
                        '请重新选择有效 Recipe，或显式切换为「直接拟合」后再运行。'
                    )
                recipe = read_recipe(str(value))
                validate_single_snapshot(recipe)
                self.angle_recipes[role] = recipe

        self.role_recipes = {}
        for role, rpath in self.role_recipe_paths.items():
            if not rpath or not self.enabled_roles.get(role, True):
                continue
            if not Path(rpath).is_file():
                raise ValueError(
                    f'{LABELS[role]} 所选单层 Recipe 文件已失效：{rpath}\n'
                    '请在「配置角色勾选、关键词与单层 Recipe」中重新选择或清空。'
                )
            recipe = read_recipe(rpath)
            validate_single_snapshot(recipe)
            self.role_recipes[role] = recipe

        self.registration_mode_value = str(self.registration_mode.currentData() or 'none')
        self.settings.setValue('vig_auto/registration_mode', self.registration_mode_value)

        self.normalize_xy = self.zero_xy.isChecked()
        self.settings.setValue('vig_auto/zero_xy', self.normalize_xy)

        for axis, combo in (('x', self.direct_x_unit), ('y', self.direct_y_unit), ('z', self.direct_z_unit)):
            self.settings.setValue(f'vig_auto/direct_{axis}_unit', str(combo.currentData() or 'mm'))
        self.settings.setValue('vig_auto/direct_delimiter', str(self.direct_delimiter.currentData() or ''))
        self.settings.setValue('vig_auto/direct_encoding', str(self.direct_encoding.currentData() or ''))
        self.reader = self._build_direct_reader()

        self.settings.setValue('vig_auto/vig_mid_um', self.vig_mid_um.value())
        self.settings.setValue('vig_auto/vig_low_um', self.vig_low_um.value())
        self.settings.setValue('vig_auto/vig_tol_mm', self.vig_tol_mm.value())
        self.settings.setValue('vig_auto/candidate_policy', str(self.candidate_policy.currentData() or 'ask'))
        self.settings.setValue('vig_auto/watch_mode', self.watch_mode.isChecked())

        self.vig_config = None
        try:
            self.owner._vig_composite_module()
            self.vig_config = {
                'electrodes': {
                    'up': {'mode': 'file'},
                    'mid': {'mode': 'fixed', 'value_um': float(self.vig_mid_um.value())},
                    'low': {'mode': 'fixed', 'value_um': float(self.vig_low_um.value())},
                },
                'calculation': {'tolerance_mm': float(self.vig_tol_mm.value())},
            }
        except ValueError as exc:
            self.vig_label.setText(f'VIG 不可用：{exc}（膜厚阶段可先计算）')

        if self.vig_config:
            values = self.vig_config['electrodes']
            self.vig_label.setText(
                f"VIG 复用三层配准 · up 逐点 · mid {values['mid']['value_um']:g} µm"
                f" · low {values['low']['value_um']:g} µm"
                f" · XY 容差 {self.vig_config['calculation']['tolerance_mm']:g} mm"
            )

        self.settings.setValue('vig_auto/root', root)
        self.settings.setValue('vig_auto/code', ', '.join(codes))
        return folders

    def toggle(self):
        if self.running or self.timer.isActive():
            self.stop()
            return
        try:
            folders = self._validate_and_load_settings()
            self.material_queue = folders
            self.material_index = 0
            self.material_summaries = []
            self.folder = self.material_queue[0]
            self.failed_stages.clear()
            self.stamps.clear()
            self.choices.clear()
            self.running = True
            self.view.setEnabled(False)
            self.open_workspace.setEnabled(False)
            self.open_output.setEnabled(False)
            self.retry_failed.setEnabled(False)
            self.progress.clear()
            self.root.setToolTip(self.root.text().strip())
            self.root.setReadOnly(True)
            self.code.setReadOnly(True)
            for control in self._settings_controls():
                control.setEnabled(False)
            self.start.setText('结束本次扫描' if self.watch_mode.isChecked() else '停止计算')
            self.sections.setCurrentIndex(0)
            if self.watch_mode.isChecked():
                self.timer.start()
            self.scan()
        except (ValueError, OSError) as exc:
            self.notice.setText(str(exc))

    def retry_failed_stages(self):
        if not self.failed_stages or self.busy:
            return
        self.failed_stages.clear()
        self.retry_failed.setEnabled(False)
        if not self.running:
            self.toggle()
        else:
            self.scan()

    def _release_lock(self):
        if self.lock is not None:
            self.lock.unlock()
            self.lock = None

    def stop(self):
        self.timer.stop()
        self.running = False
        if self.busy:
            self.start.setEnabled(False)
            self.owner._cancel_background_task()
            return
        self._release_lock()
        for control in (self.root, self.code, *self._settings_controls()):
            control.setEnabled(True)
        self.root.setReadOnly(False)
        self.code.setReadOnly(False)
        self.start.setEnabled(True)
        self.start.setText('开始计算')
        self.retry_failed.setEnabled(bool(self.failed_stages))

    def reject(self):
        self.stop()
        if not self.busy:
            super().reject()

    def _advance_material_or_finish(self, current_summary):
        self.material_summaries.append(current_summary)
        self._release_lock()
        self.stamps.clear()
        self.choices.clear()
        if self.material_index + 1 < len(self.material_queue):
            self.material_index += 1
            self.folder = self.material_queue[self.material_index]
            QTimer.singleShot(0, self.scan)
            return
        summary_text = ' | '.join(self.material_summaries)
        self.notice.setText(f'本轮集中计算结束：{summary_text}')
        self.stop()

    def scan(self):
        if self.busy or (not self.running and not self.timer.isActive()):
            return
        if self.owner._workspace_busy():
            if self.running and not self.timer.isActive():
                QTimer.singleShot(50, self.scan)
            return
        try:
            if not self.folder.is_dir():
                if not self.watch_mode.isChecked():
                    self._advance_material_or_finish(f'{self.folder.name}：目录不存在')
                    return
                self.notice.setText('等待物料目录 ' + str(self.folder))
                return
            if self.lock is None:
                lock = QLockFile(str(self.folder / '.vig-automation.lock'))
                lock.setStaleLockTime(0)
                if not lock.tryLock(0):
                    raise ValueError(f'{self.folder.name}：该物料正在另一窗口或进程中处理。')
                self.lock = lock
            self.scan_locked()
        except Exception as exc:
            if (not self.watch_mode.isChecked() or len(self.material_queue) > 1) and len(self.material_queue) > 1:
                self._advance_material_or_finish(f'{self.folder.name} 失败：{exc}')
                return
            self.stop()
            self.notice.setText(str(exc))

    def scan_locked(self):
        target = group_path(self.folder)
        state = read_state(target)
        active_keywords = {k: v for k, v in self.keywords.items() if self.enabled_roles.get(k, True)}
        found = candidates(self.folder, active_keywords) if active_keywords else {}
        plans = self.plans
        policy = str(self.candidate_policy.currentData() or 'ask')
        watch = self.watch_mode.isChecked() and len(self.material_queue) <= 1
        selected = {}
        changed = set()
        used = {}
        new_stamps = {}
        waiting = {}
        available = {role for role, paths in found.items() if paths}

        for row, role in enumerate(KEYWORDS):
            if not self.enabled_roles.get(role, True):
                self.table.removeCellWidget(row, 1)
                self.table.setItem(row, 1, QTableWidgetItem('—'))
                self.table.setItem(row, 2, QTableWidgetItem('已停用（未勾选）'))
                continue
            old = state['sources'].get(role)
            archived = old.get('relative', old['name']) if old else None
            if archived and not matches_role(Path(archived).stem, role, self.keywords[role]):
                old = archived = None
            if old:
                available.add(role)
            options = {}
            stable = True
            for path in found.get(role, ()):
                stamp = fingerprint(path)
                new_stamps[path] = stamp
                if watch:
                    stable &= self.stamps.get(path) == stamp and stamp[0] > 0
                else:
                    stable &= stamp[0] > 0
                relative = path.relative_to(self.folder).as_posix()
                if old and relative == archived and list(stamp) == old['stamp']:
                    continue
                options[relative] = (path, stamp)
            if old:
                options['已归档 · ' + archived] = None
            key = (role, tuple((name, str(value)) for name, value in options.items()))
            signature = [(p.relative_to(self.folder).as_posix(), new_stamps[p]) for p in found.get(role, ())]
            choice_id = sha256(json.dumps([str(self.folder), role, signature]).encode()).hexdigest()
            chosen = next(iter(options), None)
            if len(options) > 1:
                confirmed = self.settings.value('vig_auto/choices/' + choice_id, '')
                chosen = self.choices.get(key)
                if chosen is None and confirmed:
                    info = json.loads(confirmed)
                    if old and (archived, old['stamp']) == (info['name'], info['stamp']):
                        chosen = '已归档 · ' + archived
                    elif info['name'] in options and options[info['name']] is not None:
                        chosen = info['name']
                if chosen is None and policy != 'ask':
                    chosen = resolve_candidate(options, policy, old=old)
            self.table.removeCellWidget(row, 1)
            if not stable:
                text, status = '、'.join(options), '等文件写入稳定'
            elif chosen is None and options:
                button = QPushButton(f'{len(options)} 个候选 · 选择…')
                button.setToolTip('\n'.join(options))
                button.clicked.connect(lambda _, k=key, o=options, c=choice_id, a=old: self.choose(k, o, c, a))
                self.table.setCellWidget(row, 1, button)
                text, status = '', '待确认'
            elif chosen is None:
                text, status = '—', '等待文件'
            else:
                text, status = chosen, '已就绪'
                selected[role] = options[chosen]
                if options[chosen]:
                    path = options[chosen][0]
                    changed.add(role)
                else:
                    path = self.folder / archived
                if path in used:
                    raise ValueError(f'{path.name} 同时匹配 {LABELS[used[path]]} 和 {LABELS[role]}，请修改关键词。')
                used[path] = role
            item = QTableWidgetItem(text)
            item.setToolTip(text)
            self.table.setItem(row, 1, item)
            item = QTableWidgetItem(status)
            item.setToolTip(status)
            self.table.setItem(row, 2, item)
            if role not in selected:
                waiting[role] = LABELS[role] + '（' + status + '）'
        self.stamps = new_stamps

        def stage_enabled(stage_key):
            return all(self.enabled_roles.get(r, True) for r in stage_dependencies(stage_key))

        z_low_active_roles = {r for r in ZLOW_ROLES.values() if r in selected}
        dirty = changed_stages(
            state, changed, plans, self.gap_tolerance_mm, self.vig_config,
            self.normalize_xy, self.angle_recipes, reader=self.reader, folder=self.folder,
            role_recipes=getattr(self, 'role_recipes', None),
            registration_mode=getattr(self, 'registration_mode_value', 'none'),
            z_low_active_roles=z_low_active_roles,
        )
        dirty = {s for s in dirty if stage_enabled(s)}
        done = {
            stage
            for stage in (*STAGES, *VIG_STAGES, *ANGLE_STAGES)
            if stage in state['done'] and stage not in dirty and set(stage_dependencies(stage)) <= available
        }
        cur_failed = {s: msg for (f, s), msg in self.failed_stages.items() if f == self.folder}
        angles_expected = {
            stage for stage, roles in ANGLE_STAGES.items()
            if stage_enabled(stage) and ({roles[0], roles[2]} & available)
        }
        required = {stage for stage, deps in STAGES.items() if stage_enabled(stage) and deps[0] in available}
        if self.vig_config:
            required.update(stage for stage, gap in VIG_STAGES.items() if stage_enabled(stage) and gap in required)
        required.update(angles_expected)

        lines = []
        if len(self.material_queue) > 1:
            lines.append(f'当前物料：{self.folder.name}（{self.material_index + 1}/{len(self.material_queue)}）')
        for k in (*STAGES, *VIG_STAGES, *ANGLE_STAGES):
            if not stage_enabled(k):
                lines.append(f'{LABELS[k]}：已跳过（依赖角色未勾选）')
                continue
            deps = stage_dependencies(k)
            needs = [waiting[r] for r in deps if r in waiting]
            if deps[0].endswith('_pre') and deps[0] not in available:
                lines.append(f'{LABELS[k]}：未提供（可选）')
                continue
            if k in ANGLE_STAGES and k not in angles_expected:
                lines.append(f'{LABELS[k]}：可选，等待四层或MSD')
                continue
            if k in cur_failed:
                lines.append(f'{LABELS[k]}：失败 · {cur_failed[k]}')
                continue
            status = '已保存' if k in done else '待计算'
            if k in done:
                info = state['done'][k]
                if k in ANGLE_STAGES:
                    angles = info['angles']
                    status += f" · Rx {angles['rx_urad']:.3f} µrad，Ry {angles['ry_urad']:.3f} µrad"
                if k in VIG_STAGES and 'vig_summary' in info:
                    vs = info['vig_summary']
                    status += (
                        f" · Rx {vs['rx_urad']:.3f} µrad，Ry {vs['ry_urad']:.3f} µrad"
                        f" · RMS {vs['rms_um']:.3f} µm · 3σ {vs['std3_um']:.3f} µm"
                        f" · P97/2 {vs['p97_half_um']:.3f} µm · {vs['n_points']:,} 点"
                    )
                    if vs.get('n_errors'):
                        status += f"（异常 {vs['n_errors']}）"
                if 'mean_mm' in info:
                    status += f" · 平均膜厚 {info['mean_mm'] * 1000:.3f} µm"
                if 'matched_points' in info:
                    status += (
                        f" · 配对 {info['matched_points']:,}/{info['stack_points']:,} 点"
                        f"（跳过 {info['stack_points'] - info['matched_points']:,} 点）"
                    )
                if info.get('estimated') or info.get('partial'):
                    status += ' · ' + (info.get('warning') or '请核对结果质量')
            if needs:
                status += ' · ' + '、'.join(needs)
            lines.append(f'{LABELS[k]}：{status}')
        self.progress.setText('\n'.join(lines))

        self.view.setEnabled(bool({'gap2', 'gap2_pre'} & done))
        self.open_workspace.setEnabled(target.exists())
        self.open_output.setEnabled(target.exists())
        self.retry_failed.setEnabled(bool(self.failed_stages))

        # Schedule all runnable non-failed enabled stages in topological order for batched execution
        batch_stages = []
        for k in STAGES:
            if stage_enabled(k) and k not in done and k not in cur_failed and set(stage_dependencies(k)) <= selected.keys():
                batch_stages.append(k)
        if self.vig_config:
            for k, gap in VIG_STAGES.items():
                if (
                    stage_enabled(k)
                    and (gap in done or gap in batch_stages)
                    and k not in done
                    and k not in cur_failed
                    and set(stage_dependencies(k)) <= selected.keys()
                ):
                    batch_stages.append(k)
        for k, roles in ANGLE_STAGES.items():
            if stage_enabled(k) and k not in done and k not in cur_failed and set(roles) <= selected.keys():
                batch_stages.append(k)

        pending_dirty = dirty - set(cur_failed)
        needs_sync = bool(pending_dirty or (state['done'] and not reports_current(state))) and '__sync__' not in cur_failed
        if batch_stages or needs_sync:
            step_items = []
            first_stage = batch_stages[0] if batch_stages else None
            for k in (*STAGES, *VIG_STAGES, *ANGLE_STAGES):
                if not stage_enabled(k):
                    continue
                deps = stage_dependencies(k)
                if deps[0].endswith('_pre') and deps[0] not in available:
                    continue
                if k in ANGLE_STAGES and k not in angles_expected:
                    continue
                if k == first_stage:
                    st = 'running'
                elif k in done:
                    st = 'done'
                elif k in cur_failed:
                    st = 'failed'
                else:
                    st = 'pending'
                step_items.append((k, LABELS[k], st))
            if not batch_stages:
                step_items.append(('__sync__', '同步更新工作组与报告', 'running'))
            rem_materials = max(0, len(self.material_queue) - self.material_index - 1)
            step_header = (
                f'当前物料：{self.folder.name}（第 {self.material_index + 1} / {len(self.material_queue)} 个'
                + (f'，后续还有 {rem_materials} 个物料待执行' if rem_materials else '，当前为最后一个物料')
                + '）'
                if len(self.material_queue) > 1 else f'当前物料：{self.folder.name}'
            )
            self.start_job(
                selected, plans, batch_stages,
                step_items=step_items, step_header=step_header,
                z_low_active_roles=z_low_active_roles,
            )
            return

        # No more runnable stages for this material right now
        if not watch:
            if cur_failed:
                summary = f"{self.folder.name}（已完成 {len(done)} 阶段，失败 {len(cur_failed)} 阶段）"
            elif ({'gap3', 'gap3_pre'} & done) and not self.vig_config:
                summary = f'{self.folder.name}（膜厚已保存，VIG 待配置）'
            elif required and required <= done and 'three' in available:
                summary = f'{self.folder.name}（全部完成）'
            else:
                summary = f'{self.folder.name}（已算完当前就绪 {len(done)} 阶段）'
            self._advance_material_or_finish(summary)
            return

        # Watch mode status messages (never prematurely stop when only three_pre arrived!)
        if ({'gap3', 'gap3_pre'} & done) and not self.vig_config:
            self.notice.setText('膜厚已保存。请安装 VIG 扩展并在「扫描设置」中配置 VIG 参数，再重新计算。')
        elif required and required <= done and 'three' in available and not cur_failed:
            self.notice.setText('本件已完成 · ' + str(target))
            self.stop()
        elif cur_failed:
            self.notice.setText(f'部分阶段失败（{", ".join(LABELS.get(k, k) for k in cur_failed)}），可点击「重试失败阶段」。')
        else:
            prefix = '两层膜厚已保存，可结束本次扫描。' if 'gap2' in done else ''
            if 'gap3_pre' in done and 'three' not in available:
                prefix = '束区外阶段已保存，继续等待束区内文件。'
            self.notice.setText(prefix + '等待其余文件或候选确认。')

    def choose(self, key, options, choice_id, old):
        from PyQt6.QtWidgets import QInputDialog

        was_watching = self.timer.isActive()
        self.timer.stop()
        value, ok = QInputDialog.getItem(self, '确认测量文件', '本次使用的 ' + LABELS[key[0]], list(options), 0, False)
        if ok:
            self.choices[key] = value
            selection = options[value]
            confirmed = (
                dict(name=value, stamp=list(selection[1]))
                if selection
                else dict(name=old.get('relative', old['name']), stamp=old['stamp'])
            )
            self.settings.setValue('vig_auto/choices/' + choice_id, json.dumps(confirmed))
        if was_watching:
            self.timer.start()
        if self.running or was_watching:
            self.scan()

    def start_job(self, selected, plans, stages, *, step_items=None, step_header='', z_low_active_roles=None):
        self.busy = True
        self.table.setEnabled(False)
        self.view.setEnabled(False)
        self.open_workspace.setEnabled(False)
        stage_list = [stages] if isinstance(stages, str) else list(stages or [])
        if not stage_list:
            stage_label = f'{self.folder.name} · 更新工作组'
        elif len(stage_list) == 1:
            stage_label = f'{self.folder.name} · {LABELS.get(stage_list[0], stage_list[0])}'
        else:
            stage_label = f'{self.folder.name} · 批量执行 {len(stage_list)} 个阶段'
        self.notice.setText('正在处理 ' + stage_label)
        details = StageProgress(self, stage_label, self.stop, steps=step_items, summary_header=step_header)

        def finish(message='', failed=False, cancelled=False, outcome=None):
            self.busy = False
            self.table.setEnabled(True)
            stage_failures = (outcome or {}).get('failed') or {}
            if stage_failures:
                for failed_stage, reason in stage_failures.items():
                    self.failed_stages[(self.folder, failed_stage)] = reason or '阶段计算失败'
                self.retry_failed.setEnabled(True)
                failed = True
                if not message or message == '工作组已保存。':
                    failed_names = '、'.join(LABELS.get(k, k) for k in stage_failures)
                    message = f'部分阶段失败（{failed_names}），其余已完成阶段已保存。'
            elif failed:
                fail_key = stage_list[0] if stage_list else '__sync__'
                self.failed_stages[(self.folder, fail_key)] = message or '阶段计算失败'
                self.retry_failed.setEnabled(True)
            if cancelled or not self.running:
                self.stop()
            if message:
                self.notice.setText(message)
            details.finish(message, failed and (self.watch_mode.isChecked() and len(self.material_queue) == 1))
            if not cancelled and self.running:
                # Refresh UI summary and advance to next material or wait in watch mode
                QTimer.singleShot(0, self.scan)

        if stage_list:
            needed_roles = set()
            for s in stage_list:
                needed_roles.update(stage_dependencies(s))
                z_role = ZLOW_ROLES.get(s)
                if z_role and z_role in selected:
                    needed_roles.add(z_role)
            stage_selected = {r: selected[r] for r in needed_roles if r in selected}
        else:
            stage_selected = selected
        effective_z_low_active = (
            set(z_low_active_roles)
            if z_low_active_roles is not None
            else {r for r in ZLOW_ROLES.values() if r in selected}
        )
        started = self.owner._run_background_task(
            'VIG自动化 · ' + stage_label,
            lambda progress, event: checkpoint_stages(
                self.folder,
                stage_selected,
                plans,
                self.reader,
                self.vig_config,
                stage_list,
                progress,
                event,
                gap_tolerance_mm=self.gap_tolerance_mm,
                zero_xy=self.normalize_xy,
                angle_recipes=self.angle_recipes,
                role_recipes=getattr(self, 'role_recipes', None),
                registration_mode=getattr(self, 'registration_mode_value', 'none'),
                z_low_active_roles=effective_z_low_active,
            ),
            lambda outcome: finish('工作组已保存。', failed=False, outcome=outcome),
            lambda error: finish(error, failed=True),
            on_cancel=lambda: finish('扫描已结束，已保存的工作组可继续使用。', cancelled=True),
            on_progress=details.report,
        )
        details.open()
        if not started:
            self.busy = False
            self.table.setEnabled(True)
            details.finish('', False)
            if self.running:
                QTimer.singleShot(100, self.scan)

    def view_gap(self):
        try:
            entries, _ = read_group(group_path(self.folder), supported_suffixes())
            result = next(e for role in ('gap2', 'gap2_pre') for e in entries if e.role == role)
            self.stop()
            self.owner.tabs.setCurrentIndex(0)
            self.owner._open_layer_workspace_group([result])
        except (OSError, ValueError, StopIteration) as exc:
            self.notice.setText(str(exc))

    def open_full_workspace(self):
        try:
            entries, _ = read_group(group_path(self.folder), supported_suffixes())
            if not entries:
                raise ValueError('工作组中没有可打开的文件。')
            self.stop()
            self.owner.tabs.setCurrentIndex(0)
            self.owner._open_layer_workspace_group(entries)
        except (OSError, ValueError) as exc:
            self.notice.setText(str(exc))
