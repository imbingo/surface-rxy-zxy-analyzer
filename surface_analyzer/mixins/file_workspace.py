"""Single-layer file list and portable workspace actions."""

from copy import deepcopy
from ..edit_history import history_input_boundary
from dataclasses import replace
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from PyQt6.QtCore import QSignalBlocker, Qt, QTimer
from PyQt6.QtGui import QPalette
from PyQt6.QtWidgets import (
    QCheckBox, QDialog, QDialogButtonBox, QFileDialog, QLabel, QListWidget,
    QListWidgetItem, QMenu, QMessageBox, QStyledItemDelegate, QVBoxLayout, QWidget,
)

from ..composite_recipe import supported_suffixes
from ..dialog_paths import dialog_initial_path, remember_dialog_path, compact_report_stem
from ..file_workspace import WorkspaceFile, fingerprint, read_group, write_group
from ..format_extensions import FormatRegistry
from ..workers import TaskCancelled
from ..workspace_cache import WorkspaceCache


class WorkspaceItemDelegate(QStyledItemDelegate):
    """Reserve a trailing text column only for calculated results."""
    def paint(self, painter, option, index):
        tag = index.data(Qt.ItemDataRole.UserRole)
        if not tag:
            super().paint(painter, option, index)
            return
        from PyQt6.QtWidgets import QStyle, QStyleOptionViewItem

        row = QStyleOptionViewItem(option)
        self.initStyleOption(row, index)
        style = row.widget.style()
        text_rect = style.subElementRect(QStyle.SubElement.SE_ItemViewItemText, row, row.widget)
        width = row.fontMetrics.horizontalAdvance(tag) + 12
        row.text = row.fontMetrics.elidedText(row.text, Qt.TextElideMode.ElideRight,
                                              max(0, text_rect.width() - width))
        style.drawControl(QStyle.ControlElement.CE_ItemViewItem, row, painter, row.widget)
        painter.save()
        role = (QPalette.ColorRole.HighlightedText if row.state & QStyle.StateFlag.State_Selected
                else QPalette.ColorRole.PlaceholderText)
        painter.setPen(row.palette.color(role))
        painter.drawText(text_rect.adjusted(0, 0, -4, 0),
                         Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, tag)
        painter.restore()


class FileWorkspaceMixin:
    def _make_file_workspace(self):
        self._workspace_cache = WorkspaceCache()
        self._workspace_live_snapshot = None
        self._workspace_files = []
        self._workspace_active = None
        card = self._workspace_card = QWidget()
        card.hide()
        layout = QVBoxLayout(card)
        layout.setContentsMargins(0, 0, 0, 0)
        self._workspace_list = QListWidget()
        self._workspace_list.setItemDelegate(WorkspaceItemDelegate(self._workspace_list))
        self._workspace_list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._workspace_list.setFixedHeight(56)
        self._workspace_list.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self._workspace_list.customContextMenuRequested.connect(self._file_context_menu)
        self._workspace_list.itemClicked.connect(self._switch_workspace_item)
        self._workspace_list.itemActivated.connect(self._switch_workspace_item)
        layout.addWidget(self._workspace_list)
        return card

    def _refresh_file_workspace(self):
        self._workspace_cache.prune({entry.path for entry in self._workspace_files})
        listing = self._workspace_list
        listing.clear()
        for index, entry in enumerate(self._workspace_files):
            current = index == self._workspace_active
            state = '当前查看' if current else '已查看' if entry.recipe else '待加载'
            label = f'{entry.path.name}　·　{state}'
            if entry.group:
                label = f'{entry.role}　·　{label}　·　[{entry.group}]'
            item = QListWidgetItem(f'{entry.role} · {entry.path.name}' if entry.group else entry.path.name)
            if entry.result is not None:
                item.setData(Qt.ItemDataRole.UserRole, '计算结果')
            if entry.result is not None:
                summary = entry.result['metadata'].get('summary', '')
                item.setToolTip(f'{label}\n{summary}'.rstrip())
            else:
                item.setToolTip(f'{label}\n{entry.path}' if entry.group else str(entry.path))
            listing.addItem(item)
        if self._workspace_active is not None:
            listing.setCurrentRow(self._workspace_active)
            listing.scrollToItem(listing.currentItem())
        if listing.count():
            visible_rows = min(listing.count(), 3)
            content_height = sum(listing.sizeHintForRow(i) for i in range(visible_rows))
            listing.setFixedHeight(content_height + 2 * listing.frameWidth() + 2)
        else:
            listing.setFixedHeight(56)
        self._workspace_card.setVisible(bool(self._workspace_files))
        self.lbl_source.setVisible(self._workspace_active is None)
        self._update_workspace_heading(self._workspace_fold.isChecked())
        available = bool(self._workspace_files) and not self._workspace_busy()
        self._workspace_clear.setEnabled(available)
        self.btn_export_workspace.setEnabled(available)

    def _update_workspace_heading(self, collapsed):
        button = self._workspace_fold
        title = f'当前工作组（{len(self._workspace_files)} 项）'
        if collapsed and self._workspace_active is not None:
            title += f'  ·  当前：{self._workspace_files[self._workspace_active].path.name}'
        button.setText(title)
        self._set_disclosure(button, not collapsed)
        button.setToolTip(title)
        button.setAccessibleName(('展开' if collapsed else '收起') + '工作组文件列表')
        self._workspace_list.setVisible(not collapsed)

    def append_workspace_result(self, x, y, z_mm, *, name, quality=None, metadata=None,
                                columns=None):
        """Freeze module output in a portable, independently editable workgroup entry."""
        if getattr(self, '_automation_mode', False):
            return None
        from ..file_workspace import result_details

        details = result_details(quality, metadata)
        entries = self._workspace_files
        stem = name
        used = {entry.path.name for entry in entries}
        number = 2
        while f'{stem}.csv' in used:
            stem = f'{name}（{number}）'
            number += 1
        try:
            storage = TemporaryDirectory(prefix='surface-workspace-result-')
            path = Path(storage.name).resolve() / f'{stem}.csv'
            frame = pd.DataFrame({'X': x, 'Y': y, 'Z': z_mm})
            for label, values in ({} if columns is None else columns).items():
                frame[label] = values
            frame.to_csv(path, index=False)
            reader = {
                'input': {'layout_mode': 'point_table', 'encoding': 'utf-8',
                          'delimiter': ',', 'x_col_index': 1, 'y_col_index': 2,
                          'z_col_index': 3, 'search_start_row': 0,
                          **{f'{axis}_unit_override': 'mm' for axis in 'xyz'}},
                'units': {f'{axis}_unit': 'mm' for axis in 'xyz'},
                'large_file': {'auto_sample': False, 'mode': 'full'},
            }
            entry = WorkspaceFile(path, reader=reader, fingerprint=fingerprint(path),
                                  storage=storage, result=details)
        except (OSError, ValueError) as exc:
            self._workflow_notice('warning', '无法将结果加入工作组', str(exc))
            return None
        self._workspace_files.append(entry)
        self._refresh_file_workspace()
        return entry

    @staticmethod
    def _same_path_lexical(left, right):
        try:
            return os.path.normcase(os.path.abspath(str(left))) == os.path.normcase(os.path.abspath(str(right)))
        except (OSError, TypeError, ValueError):
            return str(left) == str(right)

    def _capture_workspace_file(self):
        active = self._workspace_active
        panel = getattr(self,'matrix_panel',None)
        if panel is not None and active is not None and self.df_raw is None:
            entry = self._workspace_files[active]
            if entry.path == panel.path:
                reader = panel.reader
                reader['matrix_view'] = (panel.angle.value(),panel.zero.isChecked(),panel.flip.isChecked(),panel.roi)
                self._workspace_files[active] = replace(entry,reader=reader)
            self._workspace_live_snapshot = None
            return
        if active is None or self.df_raw is None or self.import_info.get('mapping_required'):
            return
        entry = self._workspace_files[active]
        source = self.import_info.get('source_path')
        matches = source and self._same_path_lexical(source, entry.path)
        # Only check aliases for local temporary workspace members. Never
        # resolve arbitrary historical paths when capturing the current item.
        if source and not matches and entry.fingerprint and Path(source).name == entry.path.name:
            import tempfile
            root = Path(tempfile.gettempdir())
            paths = (Path(source), entry.path)
            if not any(str(p).startswith(('\\', '//')) for p in (*paths, root)):
                try:
                    roots = (root, root.resolve())
                    if all(any(p.is_relative_to(r) for r in roots) for p in paths):
                        matches = entry.path.samefile(source)
                except (OSError, RuntimeError, ValueError):
                    pass
        if matches:
            recipe = self._workspace_file_recipe()
            if entry.result is not None:
                for section in ('input', 'large_file'):
                    recipe[section].update(entry.reader.get(section, {}))
            self._workspace_files[active] = replace(entry, recipe=recipe)
            if self._point_selection_ready and self._task_thread is None and not self._pending_sigma_reanalysis:
                self._workspace_live_snapshot = (entry.path, self._snapshot_workspace_file(recipe, entry))

    # Snapshot data is detached from the active UI on restore. Large arrays and
    # frames are transferred by reference, with no duplicate point-cloud copy.
    _WORKSPACE_DATA_FIELDS = (
        'optical_overlay', 'absolute_raw_df', 'df_raw', 'manual_mask', 'temp_selected_mask', 'active_idx',
        'current_coeffs', 'n_filtered', 'last_metrics', '_point_selection_ready',
        '_analysis_z_full', 'last_sigma_summary', 'last_spatial_filter_summary',
        '_high_order_inputs', 'last_roi_keep_count', 'display_surface_mode', 'display_detrended',
        '_trans_cache_data', '_effective_roi_mask_cache')
    _WORKSPACE_COPY_FIELDS = (
        'optical_options', 'import_info', 'last_import_note', 'current_source_name', 'derived_columns',
        'worksheet_data', 'manual_delete_operations', '_manual_delete_mask_history',
        'pending_delete_operation', 'transform_pipeline', 'roi_enabled', 'roi_shapes',
        '_last_deletion_replay', 'smart_roi_performance')
    _WORKSPACE_LABELS = (
        'lbl_source', 'lbl_eqn', 'lbl_z', 'lbl_pv', 'lbl_ttv', 'lbl_rx', 'lbl_ry',
        'lbl_p97', 'lbl_std3', 'lbl_rms', 'lbl_filter_info')

    def _snapshot_workspace_file(self, recipe, entry):
        state = {name: getattr(self, name, None) for name in self._WORKSPACE_DATA_FIELDS}
        state.update({name: deepcopy(getattr(self, name, None))
                      for name in self._WORKSPACE_COPY_FIELDS})
        state['high_order_models'] = dict(self.high_order_models)
        return dict(state=state, recipe=deepcopy(recipe), fingerprint=entry.fingerprint,
                    labels={name: (getattr(self, name).text(), getattr(self, name).toolTip())
                            for name in self._WORKSPACE_LABELS if hasattr(self, name)},
                    view={
                        'XY': (self.canvas.ax_xy.get_xlim(), self.canvas.ax_xy.get_ylim()),
                        'XZ': (self.canvas.ax_xz.get_xlim(), self.canvas.ax_xz.get_ylim()),
                        'YZ': (self.canvas.ax_yz.get_xlim(), self.canvas.ax_yz.get_ylim()),
                        '3D': (self.canvas.ax3d.get_xlim3d(), self.canvas.ax3d.get_ylim3d(),
                               self.canvas.ax3d.get_zlim3d(), self.canvas.ax3d.elev, self.canvas.ax3d.azim)})

    @staticmethod
    def _workspace_recipe_identity(recipe):
        # Timestamps and adjustment fixtures are not single-file analysis inputs.
        return {key: value for key, value in (recipe or {}).items()
                if key not in ('created_at', 'adjustment_config', 'judgment', 'gap')}

    @history_input_boundary
    def _restore_workspace_snapshot(self, snapshot):
        from PyQt6.QtWidgets import QAbstractButton, QComboBox, QDoubleSpinBox, QSpinBox

        self._show_status('正在恢复已加载数据与分析结果，更新视图…', 5000)
        blockers = [QSignalBlocker(control) for cls in
                    (QAbstractButton, QComboBox, QDoubleSpinBox, QSpinBox)
                    for control in self.findChildren(cls)]
        try:
            for name, value in snapshot['state'].items():
                setattr(self, name, value)
            self._sync_optical_controls()
            self._df_version += 1
            self._analysis_revision += 1
            self._sigma_async_result = self._spatial_async_result = None
            self._trans_cache_key = (self._df_version, tuple(self.transform_pipeline))
            self.xy_raster.reset()
            # In-memory analysis results have XYZ but no replayable source table.
            source = self.absolute_raw_df if self.absolute_raw_df is not None else self.df_raw
            columns = [str(col) for col in source.columns]
            for axis in 'xyz':
                combo = getattr(self, f'cb_{axis}_col')
                combo.clear()
                combo.addItems(columns)
            self.apply_recipe(snapshot['recipe'], remap_current_data=False,
                              show_message=False, file_workspace=True, restore_cached=True)
            self._effective_roi_mask_cache = snapshot['state']['_effective_roi_mask_cache']
            for name, (text, tooltip) in snapshot['labels'].items():
                getattr(self, name).setText(text)
                getattr(self, name).setToolTip(tooltip)
            if self._effective_roi_mask_cache is not None and self._roi_is_active():
                tx, ty, tz = self.get_final_transformed_data(self.df_raw)
                display_z = self._analysis_z_full if self._analysis_z_full is not None else tz
                self._effective_roi_mask_cache_key = self._effective_roi_cache_signature(
                    tx, ty, display_z, self.roi_shapes, self.roi_enabled,
                    self._matrix_rc_for_current_data(), self.manual_mask)
            self._parallel_revision += 1
            self.parallel_result = None
            self.adjustment_panel.invalidate('主控已切换文件，请重新设置对应面并计算平行度。')
            self._update_parallel_result_ui()
            self._refresh_judgment('single')
            self._refresh_roi_ui(update=False)
            self._update_import_status_label()
            self.update_plots_only(preserve_view=False)
            self._restore_plot_view_state(snapshot['view'])
            self.setup_selectors()
            self.canvas.draw()
        finally:
            del blockers
        self._history_sync(record=False)
        self._show_status('已从内存恢复文件与分析结果，无需重新读取。', 5000)

    def _workspace_file_recipe(self):
        recipe = self._current_recipe_dict()
        effective_units = self.import_info.get('mapped_xyz_units', {})
        for axis in 'xyz':
            name = self.import_info.get(f'mapping_{axis}_col')
            if name:
                recipe['column_mapping'][f'{axis}_col'] = name
            if effective_units.get(axis):
                recipe['units'][f'{axis}_unit'] = effective_units[axis]
        return recipe

    def _open_layer_workspace_group(self, previews):
        self._capture_workspace_file()
        entries = list(self._workspace_files)
        group = previews[0].group
        names = {entry.group for entry in entries}
        name = group
        index = 2
        while name in names:
            name = f'{group}（{index}）'
            index += 1
        first = len(entries)
        entries.extend(replace(entry, group=name) for entry in previews)
        self._workspace_files = entries
        self.tabs.setCurrentIndex(0)
        self._workspace_fold.setChecked(False)
        self._refresh_file_workspace()
        self._open_workspace_item(entries, first)

    def _workspace_busy(self):
        return (self._task_thread is not None or self._pending_sigma_reanalysis
                or bool(getattr(self, '_workspace_append_queue', None))
                or getattr(self, '_workspace_append_inflight', None) is not None)

    def _open_workspace_item(self, entries, index, *, _preverified_fingerprint=None):
        if self._task_thread is not None or self._pending_sigma_reanalysis:
            return False
        entry = entries[index]
        try:
            observed = _preverified_fingerprint if _preverified_fingerprint is not None else fingerprint(entry.path)
            if entry.fingerprint is not None and entry.fingerprint != observed:
                raise ValueError(f'{entry.path.name} 已在磁盘上变化。可用「更换文件」重新打开。')
        except (OSError, ValueError) as exc:
            self._workflow_notice('warning', '无法打开文件', str(exc))
            self._refresh_file_workspace()
            return False

        previous_reader = self._current_recipe_dict() if entry.result is not None else None

        def done(ok):
            self._workspace_skip_recent = False
            if ok:
                entries[index] = replace(entry, fingerprint=observed)
                self._workspace_files = entries
                self._workspace_active = index
                self._capture_workspace_file()
            if not ok:
                worker = getattr(self, '_task_worker', None)
                if worker is not None and worker.cancel_event.is_set():
                    self._workspace_append_queue = []
                # Remove legacy unvalidated placeholders, keeping prior successes.
                self._workspace_files = [e for e in self._workspace_files
                    if not (e.path == entry.path and e.fingerprint is None and e.result is None)]
                if self._workspace_active is not None and self._workspace_active >= len(self._workspace_files):
                    self._workspace_active = None
            if previous_reader is not None:
                self._apply_recipe_import_settings(previous_reader, persist=False)
            self._refresh_file_workspace()
            if getattr(self, '_workspace_append_inflight', None) == entry.path:
                self._workspace_append_inflight = None
                QTimer.singleShot(0, self._continue_workspace_append)

        # Take the destination first so storing the departing large dataset
        # cannot evict the very snapshot this switch is about to use.
        cached = self._workspace_cache.take(entry.path)
        departing = self._workspace_live_snapshot
        self._workspace_live_snapshot = None
        if departing and departing[0] != entry.path and any(e.path == departing[0] for e in entries):
            self._workspace_cache.put(*departing)
        if (departing and cached and cached.get('fingerprint') == observed
                and self._workspace_recipe_identity(cached['recipe']) ==
                    self._workspace_recipe_identity(entry.recipe)):
            try:
                self._restore_workspace_snapshot(cached)
            except Exception as exc:
                # A restore can already have replaced controls and point arrays.
                # Roll back before invoking the usual asynchronous file reader.
                try:
                    self._restore_workspace_snapshot(departing[1])
                except Exception as rollback:
                    self._workflow_notice('warning', '无法恢复工作区', f'{exc}；{rollback}')
                    done(False)
                    return False
                self._show_status(f'缓存恢复失败，重新读取 {entry.path.name}：{exc}', 5000)
            else:
                done(True)
                return True

        self._workspace_skip_recent = entry.storage is not None
        try:
            started = self.load_path(
                entry.path,
                _file_recipe=entry.recipe,
                _file_reader=entry.reader,
                _file_result=entry.result,
                _completion=done,
                _history_stamp=observed,
                _preverified_path=str(entry.path) if _preverified_fingerprint is not None else None,
            )
        except (ValueError, OSError, TypeError) as exc:
            self._workspace_skip_recent = False
            self._workflow_notice('warning', '无法应用工作组设置', str(exc))
            self._refresh_file_workspace()
            return False
        if not started:
            self._workspace_skip_recent = False
        return started

    def open_workspace_file(self, path, *, _preverified_fingerprint=None):
        """Open or replace the current entry, as for traditional single-file import."""
        if self._workspace_busy():
            return False
        if not isinstance(path, (str, os.PathLike)) or self._sanitize_recent_path(str(path)) is None:
            self._workflow_notice('warning', '无法打开文件', '文件路径无效。')
            return False
        self._capture_workspace_file()
        if _preverified_fingerprint is not None:
            resolved_path = Path(path)
        else:
            try:
                resolved_path = Path(path).expanduser().resolve()
            except (RuntimeError, OSError, ValueError) as exc:
                self._workflow_notice('warning', '无法打开文件', f'文件路径无效或无法访问：{exc}')
                return False
        entries = list(self._workspace_files)
        existing = next((i for i, entry in enumerate(entries) if entry.path == resolved_path), None)
        if existing is not None and existing != self._workspace_active:
            old_entry = entries[existing]
            if old_entry.fingerprint is not None:
                if _preverified_fingerprint is not None:
                    current_fp = _preverified_fingerprint
                else:
                    try:
                        current_fp = fingerprint(resolved_path)
                    except OSError:
                        current_fp = None
                if current_fp is None or current_fp != old_entry.fingerprint:
                    entries[existing] = replace(WorkspaceFile(resolved_path), storage=old_entry.storage)
                    self._workspace_cache.discard(resolved_path)
            return self._open_workspace_item(
                entries, existing, _preverified_fingerprint=_preverified_fingerprint)
        index = self._workspace_active
        entry = WorkspaceFile(resolved_path)
        if existing is not None:
            entry = replace(entry, storage=entries[existing].storage)
        if index is None:
            index = len(entries)
            entries.append(entry)
        else:
            entries[index] = entry
        return self._open_workspace_item(
            entries, index, _preverified_fingerprint=_preverified_fingerprint)

    def _switch_workspace_item(self, item):
        index = self._workspace_list.row(item)
        if self._workspace_busy():
            self._refresh_file_workspace()
            return
        if index != self._workspace_active and index >= 0:
            self._capture_workspace_file()
            self._open_workspace_item(list(self._workspace_files), index)

    def append_workspace_files(self, paths):
        if self._workspace_busy() or getattr(self, '_workspace_append_queue', None):
            return
        known = {entry.path for entry in self._workspace_files}
        suffixes = supported_suffixes()
        current = self._current_recipe_dict()
        reader = {key: current[key] for key in ('input', 'large_file', 'units')}
        queue = []
        for value in paths:
            if not isinstance(value, (str, os.PathLike)) or not str(value).strip():
                continue
            try:
                path = Path(value).expanduser().resolve()
                is_valid = path not in known and path.suffix.casefold() in suffixes and path.is_file()
            except (RuntimeError, OSError, ValueError):
                continue
            if is_valid:
                queue.append(WorkspaceFile(path, reader=reader))
                known.add(path)
        if not queue:
            self._show_status('没有可追加的新文件。', 5000)
            return
        self._workspace_append_queue = queue
        self.tabs.setCurrentIndex(0)
        self._workspace_fold.setChecked(False)
        self._continue_workspace_append()

    def _continue_workspace_append(self):
        queue = getattr(self, '_workspace_append_queue', None)
        if (not queue and getattr(self, '_workspace_append_inflight', None) is None
                and self._task_thread is None and not getattr(self, '_window_destroyed', False)
                and not getattr(self, '_closing_after_task', False)):
            self._refresh_file_workspace()
            self._sync_history_actions()
        if (not queue or getattr(self, '_workspace_append_inflight', None) is not None
                or self._task_thread is not None or self._pending_sigma_reanalysis
                or getattr(self, '_closing_after_task', False)
                or getattr(self, '_window_destroyed', False)):
            return
        entry = queue.pop(0)
        self._workspace_append_inflight = entry.path
        self._capture_workspace_file()
        entries = list(self._workspace_files) + [entry]
        # _open_workspace_item commits only from its successful completion.
        # Pending files stay outside the workgroup/duplicate registry.
        if not self._open_workspace_item(entries, len(entries)-1):
            self._workspace_append_inflight = None
            QTimer.singleShot(0, self._continue_workspace_append)

    def choose_workspace_files(self):
        menu = QMenu(self)
        files = menu.addAction('选择文件…')
        folder = menu.addAction('扫描文件夹…')
        chosen = menu.exec(self.btn_append_workspace.mapToGlobal(self.btn_append_workspace.rect().bottomLeft()))
        if chosen is files:
            paths, _ = QFileDialog.getOpenFileNames(
                self, '追加测量文件', dialog_initial_path('import'), FormatRegistry().file_filter())
            if paths:
                remember_dialog_path('import', paths[0])
                self.append_workspace_files(paths)
        elif chosen is folder:
            root = QFileDialog.getExistingDirectory(self, '追加文件夹', dialog_initial_path('import'))
            if root:
                self._preview_workspace_folder(Path(root))

    def _preview_workspace_folder(self, root):
        suffixes = supported_suffixes()
        try:
            paths = sorted((path for path in root.rglob('*')
                            if path.is_file() and path.suffix.casefold() in suffixes),
                           key=lambda path: str(path.relative_to(root)).casefold())
        except OSError as exc:
            self._workflow_notice('warning', '扫描失败', str(exc))
            return
        dialog = QDialog(self)
        dialog.setWindowTitle('选择要追加的测量文件')
        dialog.resize(560, 430)
        layout = QVBoxLayout(dialog)
        layout.addWidget(QLabel(f'找到 {len(paths)} 个支持的文件，可取消勾选。'))
        listing = QListWidget(dialog)
        for path in paths:
            item = QListWidgetItem(str(path.relative_to(root)), listing)
            item.setCheckState(Qt.CheckState.Checked)
        layout.addWidget(listing)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        layout.addWidget(buttons)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            remember_dialog_path('import', root, directory=True)
            self.append_workspace_files(path for row, path in enumerate(paths)
                                        if listing.item(row).checkState() == Qt.CheckState.Checked)

    def _file_context_menu(self, position):
        item = self._workspace_list.itemAt(position)
        if item is None or self._workspace_busy():
            return
        index = self._workspace_list.row(item)
        menu = QMenu(self)
        remove = menu.addAction('从列表移除')
        if menu.exec(self._workspace_list.viewport().mapToGlobal(position)) is remove:
            self.remove_workspace_file(index)

    def _confirm_workspace_change(self, title, message):
        if title == '清空列表':
            dialog = QMessageBox(QMessageBox.Icon.Question, title, message,
                                 QMessageBox.StandardButton.Cancel, self)
            save = dialog.addButton('导出整组并清空', QMessageBox.ButtonRole.AcceptRole)
            clear = dialog.addButton('直接清空', QMessageBox.ButtonRole.DestructiveRole)
            dialog.setDefaultButton(QMessageBox.StandardButton.Cancel)
            dialog.exec()
            if dialog.clickedButton() is save:
                self.export_file_workspace(after_save=self._clear_workspace_entries)
            return dialog.clickedButton() is clear
        return QMessageBox.question(
            self, title, message, QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No) == QMessageBox.StandardButton.Yes

    def remove_workspace_file(self, index):
        if self._workspace_busy() or not 0 <= index < len(self._workspace_files):
            return
        self._capture_workspace_file()
        entry = self._workspace_files[index]
        recipe = entry.recipe or {}
        edited = (recipe.get('transform_pipeline') or (recipe.get('roi') or {}).get('enabled')
                  or (recipe.get('filter') or {}).get('mode_index')
                  or (recipe.get('manual_deletion') or {}).get('operations'))
        if edited and not self._confirm_workspace_change(
                '移除文件', f'移除 {entry.path.name} 并丢弃这份文件的工作区分析状态？'):
            return
        entries = list(self._workspace_files)
        entries.pop(index)
        active = self._workspace_active
        if index == active and entries:
            self._open_workspace_item(entries, min(index, len(entries) - 1))
            return
        if index == active:
            self._clear_workspace_display()
        elif active is not None and index < active:
            self._workspace_active = active - 1
        self._workspace_files = entries
        self._refresh_file_workspace()

    def clear_file_workspace(self):
        if self._workspace_busy() or not self._workspace_files:
            return
        if self._confirm_workspace_change('清空列表', '关闭列表中的全部文件，并清空主控图和分析结果？'):
            self._clear_workspace_entries()

    def _clear_workspace_entries(self):
        self._workspace_cache.clear()
        self._workspace_live_snapshot = None
        self._clear_workspace_display()
        self._workspace_files = []
        self._refresh_file_workspace()

    def _clear_workspace_display(self):
        from ..matrix_panel import detach
        detach(self)
        self._workspace_live_snapshot = None
        self._workspace_active = None
        self.df_raw = self.absolute_raw_df = self.active_idx = self.manual_mask = None
        self.last_metrics = self.current_coeffs = self.pending_recipe = None
        self.optical_overlay = None
        self.optical_options = self._default_optical_options()
        self._sync_optical_controls()
        self.import_info = {}
        self.current_source_name = '--'
        self.transform_pipeline = []
        self.derived_columns = []
        self.worksheet_data = None
        self.manual_delete_operations = []
        self._manual_delete_mask_history = []
        self.pending_delete_operation = self.temp_selected_mask = None
        self.high_order_models = {}
        self._point_selection_ready = False
        self._df_version += 1
        self.clear_rois(update=False)
        self._invalidate_smart_roi_runtime_cache(topology=True, masks=True, reason='关闭单层文件')
        for axis in 'xyz':
            getattr(self, f'cb_{axis}_col').clear()
        self.lbl_source.setText('当前数据: 未载入')
        self._update_pipeline_label()
        self._clear_result_labels()
        self.lbl_filter_info.setText('尚未载入')
        self.xy_raster.reset()
        self.canvas.set_titles()
        self.lbl_surface_residual_metrics.hide()
        for axes in (self.canvas.ax_xy, self.canvas.ax_xz, self.canvas.ax_yz, self.canvas.ax3d):
            axes.clear()
        self.canvas.draw()
        self._update_import_status_label()

    @staticmethod
    def _check_workspace_cancel(cancelled):
        if cancelled.is_set():
            raise TaskCancelled()

    def _workspace_export_options(self):
        dialog = QDialog(self)
        dialog.setWindowTitle('导出工作组')
        layout = QVBoxLayout(dialog)
        layout.addWidget(QLabel('工作组包含源文件和各文件的分析参数，可在另一台电脑导入。'))
        reports = QCheckBox('附带每份文件的报告图（PNG）')
        summary = QCheckBox('附带指标汇总（CSV）')
        layout.addWidget(reports)
        layout.addWidget(summary)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        layout.addWidget(buttons)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            return reports.isChecked(), summary.isChecked()
        return None

    def _render_workspace_attachments(self, entries, output, reports, summary, *, report_progress=None):
        import csv
        from PyQt6.QtCore import QSettings,QEvent
        from PyQt6.QtWidgets import QProgressDialog,QApplication
        from .. import theme as ui_theme
        from ..app import SurfaceAnalyzerPro

        class ReportWorkspace(SurfaceAnalyzerPro):
            def _workflow_notice(self, level, title, text):
                if level == 'critical':
                    raise ValueError(f'{title} · {text}')

        progress = None
        if report_progress is None:
            progress = QProgressDialog('正在生成工作组附件…', '取消', 0, len(entries), self)
            progress.setWindowModality(Qt.WindowModality.WindowModal)
            progress.setMinimumDuration(0)
        settings = QSettings(str(output / 'report.ini'), QSettings.Format.IniFormat)
        settings.setValue(ui_theme.THEME_SETTINGS_KEY, ui_theme.manager().preference)
        workspace = ReportWorkspace(settings=settings)
        workspace._automation_mode = True
        default_recipe = workspace._current_recipe_dict()
        default_single_metrics = deepcopy(self._single_metric_config())
        workspace.set_judgment_spec(self._judgment_spec(), persist=False, update_single=False)
        attachments, rows = [], []
        updated_entries = []
        try:
            for index, entry in enumerate(entries):
                message = f'正在生成附件 · {entry.path.name}（{index + 1}/{len(entries)}）'
                if report_progress is not None:
                    report_progress(index * 100 // len(entries), message)
                else:
                    progress.setLabelText(message)
                    progress.setValue(index)
                    if progress is not None and progress.wasCanceled():
                        raise TaskCancelled()
                before = fingerprint(entry.path)
                if entry.fingerprint is not None and entry.fingerprint != before:
                    raise ValueError(f'源文件已变化。{entry.path.name}')
                # Reset per-entry state that reset_all() does not clear so an
                # earlier entry's metrics/color scale/import settings cannot leak.
                workspace._apply_recipe_import_settings(default_recipe, persist=False)
                workspace.set_single_metric_config(deepcopy(default_single_metrics))
                workspace.cb_color_scale.blockSignals(True)
                workspace.cb_color_scale.reset_default(emit=False)
                workspace.cb_color_scale.blockSignals(False)
                workspace.canvas.xy_mode.blockSignals(True)
                workspace.canvas.xy_mode.setCurrentIndex(0)
                workspace.canvas.xy_mode.blockSignals(False)
                recipe = entry.recipe
                workspace.pending_recipe = recipe
                reader = recipe or entry.reader
                if reader:
                    workspace._apply_recipe_import_settings(reader, persist=False)
                if not workspace.load_path(entry.path, _file_recipe=recipe, _file_reader=entry.reader, _file_result=entry.result):
                    raise ValueError(f'无法导入 {entry.path.name}。')
                if fingerprint(entry.path) != before:
                    raise ValueError(f'生成附件期间源文件已变化。{entry.path.name}')
                if workspace.import_info.get('mapping_required') or workspace.last_metrics is None:
                    raise ValueError(f'请先在单层为 {entry.path.name} 完成列映射及分析。')
                # Freeze the exact source/Recipe state used for generated attachments.
                updated_entries.append(replace(entry, recipe=workspace._current_recipe_dict(), fingerprint=before))
                if reports:
                    filename = f'{index + 1:03d}-{compact_report_stem(entry.path.stem)}.png'
                    figure = workspace._render_current_single_report()
                    try:
                        figure.savefig(output / filename, dpi=150)
                    finally:
                        figure.clear()
                    attachments.append((f'reports/{filename}', output / filename))
                metrics = workspace.last_metrics
                rows.append((index + 1, entry.path.name, len(workspace.active_idx),
                             metrics['rx'], metrics['ry'], metrics['pv'], metrics['rms'],
                             metrics['std3'], metrics['ttv'], metrics['mean_z'],
                             workspace._current_metric_quality().get('label', '')))
            if progress is not None and progress.wasCanceled():
                raise TaskCancelled()
            if summary:
                path = output / 'summary.csv'
                with path.open('w', encoding='utf-8-sig', newline='') as handle:
                    writer = csv.writer(handle)
                    writer.writerow(('序号', '文件', '有效点数', 'Rx (µrad)', 'Ry (µrad)', 'PV (µm)',
                                     'RMS (µm)', '3σ (µm)', 'TTV (µm)', 'Mean Z (mm)', '结果质量'))
                    writer.writerows(rows)
                attachments.append(('summary.csv', path))
        finally:
            workspace.close()
            app=QApplication.instance()
            if app is not None:
                app.processEvents()
            workspace.deleteLater()
            if app is not None:
                app.sendPostedEvents(None,QEvent.Type.DeferredDelete)
                app.processEvents()
            if progress is not None:
                progress.close()
                progress.deleteLater()
        return tuple(updated_entries), attachments

    def export_file_workspace(self, *, after_save=None):
        if getattr(self,'matrix_panel',None) is not None and self.df_raw is None:
            from ..matrix_panel import NOTICE
            self._show_status(NOTICE,8000)
            return None
        if self._workspace_busy() or not self._workspace_files:
            return
        options = self._workspace_export_options()
        if options is None:
            return
        self._capture_workspace_file()
        active = self._workspace_active if self._workspace_active is not None else 0
        target, _ = QFileDialog.getSaveFileName(
            self, '导出为工作组', dialog_initial_path('export', '面型工作组.zip'), '工作组 (*.zip)')
        if not target:
            return
        target = Path(target)
        if target.suffix.casefold() != '.zip':
            target = target.with_name(target.name + '.zip')
        target = target.resolve()
        if target in {entry.path for entry in self._workspace_files}:
            self._workflow_notice('warning', '无法导出', '请选择不同于源文件的工作组路径。')
            return
        entries = tuple(self._workspace_files)
        attachments = []
        storage = None
        if any(options):
            from tempfile import TemporaryDirectory

            storage = TemporaryDirectory(prefix='surface-workspace-reports-')
            try:
                entries, attachments = self._render_workspace_attachments(
                    entries, Path(storage.name), *options)
            except TaskCancelled:
                storage.cleanup()
                return
            except (ValueError, OSError, RuntimeError) as exc:
                storage.cleanup()
                self._workflow_notice('warning', '无法生成工作组附件', str(exc))
                return
        remember_dialog_path('export', target)

        def save(progress, cancelled):
            progress(10, '正在写入源文件与各文件分析参数…')
            try:
                write_group(target, entries, active, attachments=attachments,
                            check_cancel=lambda: self._check_workspace_cancel(cancelled))
            finally:
                if storage is not None:
                    storage.cleanup()

        def saved(_):
            if after_save is not None:
                after_save()
            self._show_status(f'已导出 {target.name}', 7000)

        self._run_background_task('导出工作组', save, saved)

    def import_file_workspace(self, *, paths=None):
        if self._workspace_busy():
            return
        if paths is None:
            path, _ = QFileDialog.getOpenFileName(
                self, '导入工作组', dialog_initial_path('import'), '工作组 (*.zip)')
            if not path:
                return
            paths = [path]
        append = False
        if self._workspace_files:
            dialog = QMessageBox(QMessageBox.Icon.Question, '导入工作组',
                                 '怎样导入这组文件？', QMessageBox.StandardButton.Cancel, self)
            replace_group = dialog.addButton('替换当前组', QMessageBox.ButtonRole.DestructiveRole)
            append_group = dialog.addButton('追加到当前组', QMessageBox.ButtonRole.AcceptRole)
            dialog.exec()
            chosen = dialog.clickedButton()
            if chosen not in (replace_group, append_group):
                return
            append = chosen is append_group
        self._capture_workspace_file()
        previous = list(self._workspace_files) if append else []
        suffixes = supported_suffixes()
        remember_dialog_path('import', paths[-1])

        def load(progress, cancelled):
            entries = []
            active = 0
            for index, path in enumerate(paths):
                progress(index * 100 // len(paths), f'正在解包并校验工作组 · {Path(path).name}')
                group, selected = read_group(
                    path, suffixes, check_cancel=lambda: self._check_workspace_cancel(cancelled))
                active = len(entries) + selected
                entries.extend(group)
            return entries, active

        def ready(result):
            entries, active = result
            self._workspace_group_pending_open = (previous + entries, len(previous) + active)

        self._run_background_task('导入工作组', load, ready)

    def _finish_file_workspace_task(self):
        pending = getattr(self, '_workspace_group_pending_open', None)
        self._workspace_group_pending_open = None
        self._refresh_file_workspace()
        if pending:
            self._open_workspace_item(*pending)
            return
        self._continue_workspace_append()
