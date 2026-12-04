"""Monitor a single material directory until stopped or all checkpoints are saved."""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from time import monotonic

from PyQt6.QtCore import QLockFile, QTimer, QUrl, Qt
from PyQt6.QtGui import QDesktopServices
from PyQt6.QtWidgets import (QCheckBox, QComboBox, QDoubleSpinBox, QDialog, QDialogButtonBox, QFileDialog, QFormLayout,
    QHBoxLayout, QLabel, QLineEdit, QPushButton, QTableWidget, QTableWidgetItem, QVBoxLayout,
    QHeaderView, QMessageBox, QPlainTextEdit, QProgressBar, QTabWidget, QWidget,
    QSplitter, QScrollArea, QSizePolicy, QAbstractItemView, QFrame)

from .file_workspace import fingerprint, read_group
from .composite_recipe import supported_suffixes, validate_single_snapshot
from .recipe_library import read_recipe
from .vig_automation import (KEYWORDS, LABELS, STAGES, ANGLE_ROLES, candidates, checkpoint, group_path,
                             material_folder, read_state, thickness_recipe, DEFAULT_GAP_TOLERANCE_UM,
                             VIG_STAGES, ANGLE_STAGES, stage_dependencies, changed_stages, matches_role, reports_current,
                             keyword_terms)



class StatusText(QPlainTextEdit):
    """Bound status content to its own viewport, without resizing the dialog."""
    def __init__(self, text='', parent=None):
        super().__init__(parent)
        self.setReadOnly(True)
        self.setTabChangesFocus(True)
        self.setMaximumBlockCount(128)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setMinimumSize(0,0)
        self.setText(text)

    def setText(self, text):
        if text==self.toPlainText():
            return
        scrollbar=self.verticalScrollBar()
        position=scrollbar.value()
        self.setPlainText(text)
        scrollbar.setValue(position)

    def text(self):
        return self.toPlainText()


class StageProgress(QDialog):
    def __init__(self, parent, stage, cancel):
        super().__init__(parent)
        self.setWindowTitle('VIG自动化运行进度 · ' + stage)
        self.resize(680, 400)
        self.started = monotonic()
        self.latest = '准备任务'
        self.cancel = cancel
        layout = QVBoxLayout(self)
        self.status = QLabel()
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        self.bar = QProgressBar()
        layout.addWidget(self.bar)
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

    def update_status(self):
        elapsed = int(monotonic() - self.started)
        self.status.setText(f'{self.latest} · 已运行 {elapsed // 60:02d}:{elapsed % 60:02d}')

    def report(self, value, message):
        self.bar.setValue(max(self.bar.value(), value))
        if message != self.latest:
            self.latest = message
            self.log.appendPlainText(message)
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


class VigAutomationDialog(QDialog):
    def __init__(self, owner):
        super().__init__(owner)
        self.owner = owner
        self.settings = owner.settings
        self.setWindowTitle('VIG自动化')
        self.setMinimumSize(760,560)
        available=self.screen().availableGeometry()
        self.resize(min(1100,max(760,available.width()-60)),
                    min(720,max(560,available.height()-70)))
        self.timer = QTimer(self)
        self.timer.setInterval(2000)
        self.timer.timeout.connect(self.scan)
        self.folder = self.lock = None
        self.busy = False
        self.stamps = {}
        self.choices = {}
        self.keywords = {k:self.settings.value('vig_auto/keyword_'+k,v) for k,v in KEYWORDS.items()}
        layout = QVBoxLayout(self)
        form = QFormLayout()
        layout.addLayout(form)
        root_row = QHBoxLayout()
        self.root = QLineEdit(self.settings.value('vig_auto/root',''))
        browse = self.browse = QPushButton('浏览…')
        browse.clicked.connect(self.pick_root)
        root_row.addWidget(self.root)
        root_row.addWidget(browse)
        form.addRow('监控目录',root_row)
        self.code = QLineEdit(self.settings.value('vig_auto/code',''))
        form.addRow('物料编码',self.code)
        self.sections=QTabWidget()
        layout.addWidget(self.sections,1)
        run_page=QWidget()
        run_layout=QVBoxLayout(run_page)
        run_layout.setContentsMargins(0,8,0,0)
        self.sections.addTab(run_page,'文件匹配与进度')
        settings_scroll=QScrollArea()
        settings_scroll.setWidgetResizable(True)
        settings_scroll.setFrameShape(QFrame.Shape.NoFrame)
        settings_page=QWidget()
        settings_form=QFormLayout(settings_page)
        settings_scroll.setWidget(settings_page)
        self.sections.addTab(settings_scroll,'扫描设置')
        self.recipes = {}
        self.recipe_browse_buttons = []
        library = owner._recipe_library()
        recipes,_ = library.entries()
        self.angle_selectors = {}
        recipe_tabs = QTabWidget()
        settings_form.addRow(recipe_tabs)
        for title, selectors, roles, is_angle in (
                ('两层 / 三层膜厚', self.recipes, STAGES, False),
                ('四层膜厚 Rx/Ry', self.angle_selectors, ANGLE_ROLES, True)):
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
                selectors[role] = combo
                browse_recipe = QPushButton('打开 Recipe…')
                browse_recipe.clicked.connect(
                    lambda checked=False, selector=combo, angle=is_angle: self.open_recipe_file(selector, angle))
                self.recipe_browse_buttons.append(browse_recipe)
                recipe_row = QHBoxLayout()
                recipe_row.addWidget(combo, 1)
                recipe_row.addWidget(browse_recipe)
                recipe_form.addRow(LABELS[role], recipe_row)
        self.zero_xy = QCheckBox('各层有效扫描点集 XY 中心归零')
        self.zero_xy.setChecked(self.settings.value('vig_auto/zero_xy', False, type=bool))
        self.zero_xy.setToolTip('列映射后按完整有效扫描点集的 XY 包围盒中心归零，再应用 Recipe ROI、删点和滤波。')
        settings_form.addRow(self.zero_xy)
        self.gap_tolerance = QDoubleSpinBox()
        self.gap_tolerance.setDecimals(3)
        self.gap_tolerance.setRange(.001, 10000)
        self.gap_tolerance.setSingleStep(.1)
        self.gap_tolerance.setSuffix(' µm')
        self.gap_tolerance.setValue(self.settings.value(
            'vig_auto/gap_tolerance_um', DEFAULT_GAP_TOLERANCE_UM, type=float))
        settings_form.addRow('膜厚 XY 匹配容差（直接相减）', self.gap_tolerance)
        self.rules = QPushButton('配置关键词…')
        self.rules.clicked.connect(self.edit_keywords)
        self.start = QPushButton('执行数据扫描')
        self.start.clicked.connect(self.toggle)
        settings_form.addRow('文件角色识别',self.rules)
        self.splitter=QSplitter(Qt.Orientation.Horizontal)
        self.splitter.setChildrenCollapsible(False)
        run_layout.addWidget(self.splitter,1)
        files=QWidget()
        files.setMinimumWidth(350)
        files_layout=QVBoxLayout(files)
        files_layout.setContentsMargins(0,0,8,0)
        files_layout.addWidget(QLabel('文件匹配 · 束区内 / 束区外'))
        self.splitter.addWidget(files)
        stages=QWidget()
        stages.setMinimumWidth(220)
        stages_layout=QVBoxLayout(stages)
        stages_layout.setContentsMargins(8,0,0,0)
        stages_layout.addWidget(QLabel('阶段进度'))
        self.splitter.addWidget(stages)
        self.splitter.setStretchFactor(0,3)
        self.splitter.setStretchFactor(1,2)
        self.splitter.setSizes([660,360])
        self.table = QTableWidget(len(KEYWORDS),3)
        self.table.setAccessibleName('VIG文件匹配列表')
        self.table.setHorizontalHeaderLabels(['文件角色','匹配文件','状态'])
        self.table.horizontalHeader().setSectionResizeMode(0,QHeaderView.ResizeMode.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(1,QHeaderView.ResizeMode.Stretch)
        self.table.horizontalHeader().setSectionResizeMode(2,QHeaderView.ResizeMode.ResizeToContents)
        self.table.setMinimumHeight(230)
        self.table.setWordWrap(False)
        self.table.setTextElideMode(Qt.TextElideMode.ElideMiddle)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setAlternatingRowColors(True)
        self.table.setVerticalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.table.verticalHeader().setDefaultSectionSize(29)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.verticalHeader().hide()
        for i,k in enumerate(KEYWORDS):
            self.table.setItem(i,0,QTableWidgetItem(LABELS[k]))
            self.table.setItem(i,1,QTableWidgetItem('尚未扫描'))
            self.table.setItem(i,2,QTableWidgetItem('等待扫描'))
        files_layout.addWidget(self.table,1)
        self.vig_label = QLabel()
        self.vig_label.setWordWrap(True)
        self.vig_label.setSizePolicy(QSizePolicy.Policy.Ignored,QSizePolicy.Policy.Preferred)
        self.vig_label.setMaximumHeight(72)
        stages_layout.addWidget(self.vig_label)
        self.progress = StatusText('开始扫描后，显示各阶段的缺失文件、计算状态和结果。\n\n同一区域所需文件齐全即可先计算，不必等待全部文件。')
        self.progress.setAccessibleName('VIG阶段进度')
        stages_layout.addWidget(self.progress,1)
        self.notice = StatusText('扫描本物料目录及各级子目录，自动跳过「分析结果」。')
        self.notice.setAccessibleName('VIG扫描状态')
        self.notice.setFixedHeight(54)
        self.notice.setFrameShape(QFrame.Shape.NoFrame)
        layout.addWidget(self.notice)
        actions = QHBoxLayout()
        self.view = QPushButton('查看两层膜厚')
        self.view.clicked.connect(self.view_gap)
        self.view.setEnabled(False)
        self.open_output = QPushButton('打开结果目录')
        self.open_output.clicked.connect(lambda:QDesktopServices.openUrl(QUrl.fromLocalFile(str(group_path(self.folder).parent))))
        self.open_output.setEnabled(False)
        actions.addWidget(self.view)
        actions.addWidget(self.open_output)
        actions.addStretch()
        self.start.setObjectName('accentBtn')
        actions.addWidget(self.start)
        layout.addLayout(actions)

    def open_recipe_file(self, selector, angle=False):
        path, _ = QFileDialog.getOpenFileName(self, '打开单层 Recipe' if angle else '打开膜厚组合 Recipe', '', 'Recipe (*.json)')
        if not path:
            return
        try:
            recipe = read_recipe(path)
            (validate_single_snapshot if angle else thickness_recipe)(recipe)
        except (OSError, ValueError) as error:
            QMessageBox.warning(self, '无法使用该 Recipe', str(error))
            return
        index = selector.findData(path)
        if index < 0:
            selector.addItem(recipe['name'], path)
            index = selector.count() - 1
        selector.setCurrentIndex(index)

    def pick_root(self):
        value = QFileDialog.getExistingDirectory(self,'选择监控目录',self.root.text())
        if value:
            self.root.setText(value)

    def edit_keywords(self):
        dlg = QDialog(self)
        dlg.setWindowTitle('文件名关键词')
        form = QFormLayout(dlg)
        note = QLabel('多个关键词用空格分隔，文件名须同时包含，顺序不限。\n'
                      '例如：mid 束区，可匹配“束区_0050_mid测试.csv”。\n'
                      '不区分英文大小写；* 等符号按普通字符匹配。原有束区／非束区排除规则保留。')
        note.setWordWrap(True)
        form.addRow(note)
        fields = {k:QLineEdit(v) for k,v in self.keywords.items()}
        for role, field in fields.items():
            form.addRow(LABELS[role],field)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(dlg.accept)
        buttons.rejected.connect(dlg.reject)
        form.addRow(buttons)
        if dlg.exec():
            values = {k:v.text().strip() for k,v in fields.items()}
            if not all(keyword_terms(v) for v in values.values()) or len({keyword_terms(v) for v in values.values()}) != len(values):
                QMessageBox.warning(self,'关键词','请为各角色填写非空且不同的关键词组合；仅调整词序、空格或大小写不算不同。')
                return
            self.keywords = values
            for k,v in values.items():
                self.settings.setValue('vig_auto/keyword_'+k,v)

    def toggle(self):
        if self.timer.isActive():
            self.stop()
            return
        try:
            root = self.root.text().strip()
            if not root or not Path(root).is_dir():
                raise ValueError('请选择已有监控目录。')
            self.folder = material_folder(Path(root).resolve(),self.code.text().strip())
            self.gap_tolerance_mm = self.gap_tolerance.value() / 1000
            self.settings.setValue('vig_auto/gap_tolerance_um', self.gap_tolerance.value())
            self.plans = {}
            for stage,box in self.recipes.items():
                value = box.currentData()
                self.plans[stage] = thickness_recipe(read_recipe(value)) if value else None
            self.angle_recipes = {}
            for role, box in self.angle_selectors.items():
                if path := box.currentData():
                    recipe = read_recipe(path)
                    validate_single_snapshot(recipe)
                    self.angle_recipes[role] = recipe
            self.normalize_xy = self.zero_xy.isChecked()
            self.settings.setValue('vig_auto/zero_xy', self.normalize_xy)
            current = self.owner._current_recipe_dict()
            self.reader = {k:deepcopy(current[k]) for k in ('units','input','large_file')}
            self.reader['large_file'].update(auto_sample=False,mode='full')
            self.vig_config = None
            try:
                module = self.owner._vig_composite_module()
                self.vig_config = {'electrodes':{'up':{'mode':'file'}, **{k:{'mode':'fixed',
                    'value_um':module.thickness_spins[k].value()} for k in ('mid','low')}},
                    'calculation':{'tolerance_mm':module.tolerance_spin.value()}}
                if any(module.slots.get(k) is not None for k in ('mid','low')):
                    self.vig_config = None
            except ValueError:
                pass
            if self.vig_config:
                values = self.vig_config['electrodes']
                self.vig_label.setText(f"VIG 复用三层配准 · up 逐点 · mid {values['mid']['value_um']:g} µm"
                                       f" · low {values['low']['value_um']:g} µm"
                                       f" · XY 容差 {self.vig_config['calculation']['tolerance_mm']:g} mm")
            else:
                self.vig_label.setText('VIG 待配置：需要 VIG 扩展及 mid、low 固定厚度。膜厚可先计算。')
            self.settings.setValue('vig_auto/root',root)
            self.settings.setValue('vig_auto/code',self.folder.name)
            self.stamps.clear()
            self.choices.clear()
            self.view.setEnabled(False)
            self.open_output.setEnabled(False)
            self.progress.clear()
            self.root.setToolTip(root)
            self.root.setReadOnly(True)
            self.code.setReadOnly(True)
            for control in (self.browse,self.rules,self.gap_tolerance,self.zero_xy,*self.recipes.values(),*self.angle_selectors.values(),*self.recipe_browse_buttons):
                control.setEnabled(False)
            self.start.setText('结束本次扫描')
            self.sections.setCurrentIndex(0)
            self.timer.start()
            self.scan()
        except (ValueError,OSError) as exc:
            self.notice.setText(str(exc))

    def stop(self):
        self.timer.stop()
        if self.busy:
            self.start.setEnabled(False)
            self.owner._cancel_background_task()
            return
        if self.lock:
            self.lock.unlock()
            self.lock = None
        for control in (self.root,self.code,self.browse,self.rules,self.gap_tolerance,self.zero_xy,*self.recipes.values(),*self.angle_selectors.values(),*self.recipe_browse_buttons):
            control.setEnabled(True)
        self.root.setReadOnly(False)
        self.code.setReadOnly(False)
        self.start.setEnabled(True)
        self.start.setText('执行数据扫描')

    def reject(self):
        self.stop()
        if not self.busy:
            super().reject()

    def scan(self):
        if self.busy or self.owner._workspace_busy():
            return
        try:
            if not self.folder.is_dir():
                self.notice.setText('等待物料目录 '+str(self.folder))
                return
            if self.lock is None:
                lock = QLockFile(str(self.folder/'.vig-automation.lock'))
                lock.setStaleLockTime(0)
                if not lock.tryLock(0):
                    raise ValueError('该物料正在另一窗口或进程中处理。')
                self.lock = lock
            self.scan_locked()
        except (ValueError,OSError,KeyError) as exc:
            self.stop()
            self.notice.setText(str(exc))

    def scan_locked(self):
        target = group_path(self.folder)
        state = read_state(target)
        found = candidates(self.folder,self.keywords)
        plans = self.plans
        selected = {}
        changed = set()
        used = {}
        new_stamps = {}
        waiting = {}
        available = {role for role, paths in found.items() if paths}
        for row,role in enumerate(KEYWORDS):
            old = state['sources'].get(role)
            archived = old.get('relative',old['name']) if old else None
            if archived and not matches_role(Path(archived).stem, role, self.keywords[role]):
                old = archived = None
            if old:
                available.add(role)
            options = {}
            stable = True
            for path in found[role]:
                stamp = fingerprint(path)
                new_stamps[path] = stamp
                stable &= self.stamps.get(path)==stamp and stamp[0]>0
                relative = path.relative_to(self.folder).as_posix()
                if old and relative==archived and list(stamp)==old['stamp']:
                    continue
                options[relative] = (path,stamp)
            if old:
                options['已归档 · '+archived] = None
            key = (role,tuple((name,str(value)) for name,value in options.items()))
            # Remember the operator's choice for exactly this set of file revisions.
            # Any new or modified candidate requires another explicit choice.
            signature = [(p.relative_to(self.folder).as_posix(),new_stamps[p]) for p in found[role]]
            choice_id = sha256(json.dumps([str(self.folder),role,signature]).encode()).hexdigest()
            chosen = next(iter(options),None)
            if len(options)>1:
                confirmed = self.settings.value('vig_auto/choices/'+choice_id,'')
                chosen = self.choices.get(key)
                if chosen is None and confirmed:
                    info = json.loads(confirmed)
                    if old and (archived,old['stamp'])==(info['name'],info['stamp']):
                        chosen = '已归档 · '+archived
                    elif info['name'] in options and options[info['name']] is not None:
                        chosen = info['name']
            self.table.removeCellWidget(row,1)
            if not stable:
                text,status = '、'.join(options),'等文件写入稳定'
            elif chosen is None and options:
                button = QPushButton(f'{len(options)} 个候选 · 选择…')
                button.setToolTip('\n'.join(options))
                button.clicked.connect(lambda _,k=key,o=options,c=choice_id,a=old:self.choose(k,o,c,a))
                self.table.setCellWidget(row,1,button)
                text,status = '', '待确认'
            elif chosen is None:
                text,status = '—','等待文件'
            else:
                text,status = chosen,'已就绪'
                selected[role] = options[chosen]
                if options[chosen]:
                    path = options[chosen][0]
                    changed.add(role)
                else:
                    path = self.folder/archived
                if path in used:
                    raise ValueError(f'{path.name} 同时匹配 {LABELS[used[path]]} 和 {LABELS[role]}，请修改关键词。')
                used[path] = role
            item=QTableWidgetItem(text)
            item.setToolTip(text)
            self.table.setItem(row,1,item)
            item=QTableWidgetItem(status)
            item.setToolTip(status)
            self.table.setItem(row,2,item)
            if role not in selected:
                waiting[role] = LABELS[role]+'（'+status+'）'
        self.stamps = new_stamps
        dirty = changed_stages(state, changed, plans, self.gap_tolerance_mm, self.vig_config,
                               self.normalize_xy, self.angle_recipes)
        done = {stage for stage in (*STAGES, *VIG_STAGES, *ANGLE_STAGES)
                if stage in state['done'] and stage not in dirty
                and set(stage_dependencies(stage)) <= available}
        angles_expected = {stage for stage, roles in ANGLE_STAGES.items()
                           if {roles[0], roles[2]} & available}
        required = {stage for stage, deps in STAGES.items() if deps[0] in available}
        if self.vig_config:
            required.update(stage for stage, gap in VIG_STAGES.items() if gap in required)
        required.update(angles_expected)
        lines = []
        for k in (*STAGES, *VIG_STAGES, *ANGLE_STAGES):
            deps = stage_dependencies(k)
            needs = [waiting[r] for r in deps if r in waiting]
            if deps[0].endswith('_pre') and deps[0] not in available:
                lines.append(f'{LABELS[k]}：未提供（可选）')
                continue
            status = '已保存' if k in done else '待计算'
            if k in ANGLE_STAGES and k not in angles_expected:
                lines.append(f'{LABELS[k]}：可选，等待四层或MSD')
                continue
            if k in done:
                info = state['done'][k]
                if k in ANGLE_STAGES:
                    angles = info['angles']
                    status += f" · Rx {angles['rx_urad']:.3f} µrad，Ry {angles['ry_urad']:.3f} µrad"
                if 'mean_mm' in info:
                    status += f" · 平均膜厚 {info['mean_mm'] * 1000:.3f} µm"
                if 'matched_points' in info:
                    status += (f" · 配对 {info['matched_points']:,}/{info['stack_points']:,} 点"
                               f"（跳过 {info['stack_points'] - info['matched_points']:,} 点）")
                if info['estimated'] or info['partial']:
                    status += ' · '+(info['warning'] or '请核对结果质量')
            if needs:
                status += ' · '+ '、'.join(needs)
            lines.append(f'{LABELS[k]}：{status}')
        self.progress.setText('\n'.join(lines))
        self.view.setEnabled(bool({'gap2', 'gap2_pre'} & done))
        self.open_output.setEnabled(target.exists())
        stage = next((k for k in STAGES if k not in done
                      and set(stage_dependencies(k)) <= selected.keys()), None)
        if stage is None and self.vig_config:
            stage = next((k for k, gap in VIG_STAGES.items() if gap in done and k not in done
                          and set(stage_dependencies(k)) <= selected.keys()), None)
        if stage is None:
            stage = next((k for k, roles in ANGLE_STAGES.items()
                          if k not in done and set(roles) <= selected.keys()), None)
        if (stage is not None or dirty
                or (state['done'] and not reports_current(state))):
            self.start_job(selected, plans, stage)
        elif 'gap3' in done and not self.vig_config:
            self.notice.setText('膜厚已保存。请安装 VIG 扩展并在 VIG 页设置 mid、low 固定厚度，再重新扫描。')
        elif required and required <= done and {'three', 'three_pre'} & available:
            self.notice.setText('本件已完成 · '+str(target))
            self.stop()
        else:
            self.notice.setText(('两层膜厚已保存，可结束本次扫描。' if 'gap2' in done else '')+
                                '等待其余文件或候选确认。')

    def choose(self,key,options,choice_id,old):
        from PyQt6.QtWidgets import QInputDialog
        self.timer.stop()
        value,ok = QInputDialog.getItem(self,'确认测量文件','本次使用的 '+LABELS[key[0]],list(options),0,False)
        if ok:
            self.choices[key] = value
            selection = options[value]
            confirmed = (dict(name=value,stamp=list(selection[1])) if selection else
                         dict(name=old.get('relative',old['name']),stamp=old['stamp']))
            self.settings.setValue('vig_auto/choices/'+choice_id,json.dumps(confirmed))
        self.timer.start()
        self.scan()

    def start_job(self,selected,plans,stage):
        self.busy = True
        self.table.setEnabled(False)
        self.view.setEnabled(False)
        stage_label = LABELS.get(stage,'输入变更')
        self.notice.setText('正在处理 '+stage_label)
        details = StageProgress(self, stage_label, self.stop)
        def finish(message='',failed=False):
            self.busy = False
            self.table.setEnabled(True)
            if failed or not self.timer.isActive():
                self.stop()
            if message:
                self.notice.setText(message)
            details.finish(message,failed)
        started = self.owner._run_background_task(
            'VIG自动化 · '+LABELS.get(stage,'更新输入'),
            lambda progress,event:checkpoint(self.folder,selected,plans,self.reader,self.vig_config,
                                              stage,progress,event,gap_tolerance_mm=self.gap_tolerance_mm,
                                              zero_xy=self.normalize_xy,
                                              angle_recipes=self.angle_recipes),
            lambda _:finish('工作组已保存。'),lambda error:finish(error,True),
            on_cancel=lambda:finish('扫描已结束，已保存的工作组可继续使用。'),
            on_progress=details.report)
        details.open()
        if not started:
            finish('请等待主控任务完成。',True)

    def view_gap(self):
        try:
            entries,_ = read_group(group_path(self.folder),supported_suffixes())
            result = next(e for role in ('gap2', 'gap2_pre') for e in entries if e.role == role)
            self.stop()
            self.owner.tabs.setCurrentIndex(0)
            self.owner._open_layer_workspace_group([result])
            self.accept()
        except (OSError,ValueError,StopIteration) as exc:
            self.notice.setText(str(exc))
