"""DataIOMixin extracted from the V3.9.3 application."""

from .matrix_reader import MatrixReaderMixin
from .point_reader import PointReaderMixin
from .instrument_text_reader import InstrumentTextReaderMixin
from .. import matrix_source
from ..native_plane import NativeMatrixSource
from ..edit_history import history_input_boundary
import re
import unicodedata
import copy
from contextlib import ExitStack
from pathlib import Path
from uuid import uuid4

import pandas as pd
import numpy as np
from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QPushButton,
    QFileDialog, QLabel, QSplitter, QGroupBox, QGridLayout, QMessageBox,
    QScrollArea, QComboBox, QTabWidget, QDoubleSpinBox, QSpinBox, QCheckBox,
    QDialog, QDialogButtonBox, QFrame, QSizePolicy, QGraphicsDropShadowEffect,
    QStackedWidget, QSizeGrip, QToolButton,
)
from PyQt6.QtCore import Qt, QPoint, QPointF, QEvent, QSettings, QThread, QSignalBlocker
from PyQt6.QtGui import QColor, QPixmap, QPainter, QPen
from ..workers import TaskCancelled, sha256_file_dialog

from ..widgets import NoWheelSpinBox, NoWheelDoubleSpinBox, NoWheelComboBox
from ..config import MISSING_TEXT_TOKENS as _CONFIG_MISSING_TEXT_TOKENS
from ..delimited_text import detect_delimiter, tokenize_delimited_line
from ..data_scale import scale_summary
from ..dialog_paths import dialog_initial_path, remember_dialog_path
from ..format_extensions import FormatRegistry, ReadContext, BUILTIN_INSTRUMENT_SUFFIXES
from ..plotting import DEFAULT_3D_AZIMUTH, DEFAULT_3D_ELEVATION
from ..import_preflight import IMPORT_GUARD_POLICY, validate_selected_layout
from ..text_scan import prefix_lines, blank_record, PrefixSearchLimitError
from ..matrix_sampling import pixel_pitch_summary


_NORMALIZED_MISSING_TOKENS = frozenset(
    ' '.join(str(item).strip().casefold().split())
    for item in _CONFIG_MISSING_TEXT_TOKENS
)


class DataIOMixin(MatrixReaderMixin, PointReaderMixin, InstrumentTextReaderMixin):
    def _resolve_matrix_pitch(self, metadata):
        if str(getattr(self, 'pitch_source', 'auto')) == 'manual':
            x, y = float(self.height_matrix_pitch_x_um), float(self.height_matrix_pitch_y_um)
            source = '用户手动'
        else:
            fields = set(metadata.get('detected_fields', []))
            missing = [axis for axis in ('X', 'Y')
                       if 'XY校准' not in fields and f'Pitch {axis}' not in fields]
            if missing:
                raise ValueError('Auto 未识别到可靠的 '+ '/'.join(missing) + ' Pitch；请在导入策略中选择手动输入并填写实际采样间距。')
            x, y = float(metadata['pitch_x_um']), float(metadata['pitch_y_um'])
            source = '可靠文件metadata'
        if not np.isfinite([x,y]).all() or min(x,y) <= 0:
            raise ValueError('Pitch 必须为有限的正数，请检查文件校准信息或手动设置。')
        return x,y,source

    def open_data_preview(self):
        if getattr(self,'matrix_panel',None) is not None and self.df_raw is None:
            from ..matrix_panel import NOTICE
            self._show_status(NOTICE,8000)
            return None
        if getattr(self, '_task_thread', None) is not None:
            self._show_status('请等待当前任务完成后预览。', 4000)
            return
        if self.absolute_raw_df is None:
            self._show_status('请先载入数据文件。', 4000)
            return
        from ..worksheet_dialog import DataPreviewDialog
        DataPreviewDialog(self).exec()

    def _prepare_derived_frame(self, base, definitions, worksheet=None):
        from ..data_preview import derive_columns
        if worksheet:
            from ..worksheet import Worksheet
            sheet = Worksheet(base, worksheet)
            calculate = lambda progress,cancel: sheet.evaluate(cancel,progress)
        else:
            calculate = lambda progress,cancel: derive_columns(base, definitions, cancel)
        if (worksheet or definitions) and self.isVisible():
            from ..workers import run_cancelable_dialog
            return run_cancelable_dialog(self, '正在回放数据公式', calculate)
        return calculate(None,None)

    def _materialize_derived_columns(self, definitions, worksheet=None, prepared_frame=None):
        previous = getattr(self, 'derived_columns', [])
        if self.absolute_raw_df is not None:
            base = self.absolute_raw_df.drop(columns=[d['name'] for d in previous], errors='ignore')
            frame = prepared_frame if prepared_frame is not None else self._prepare_derived_frame(base,definitions,worksheet)
            self.absolute_raw_df = frame
            for combo in (self.cb_x_col, self.cb_y_col, self.cb_z_col):
                current = combo.currentText()
                combo.blockSignals(True)
                combo.clear()
                combo.addItems([str(c) for c in frame.columns])
                combo.setCurrentText(current)
                combo.blockSignals(False)
        self.derived_columns = copy.deepcopy(definitions)
        self.worksheet_data = copy.deepcopy(worksheet)
        self.import_info['derived_columns'] = copy.deepcopy(definitions)
        self.import_info['worksheet'] = copy.deepcopy(worksheet)

    def _commit_derived_preview(self, frame, definitions, target, unit, mapping=None, worksheet=None):
        # Validate the complete mapping before replacing any analysis state.
        x, y = self.cb_x_col.currentText(), self.cb_y_col.currentText()
        if mapping is not None:
            x, y = mapping[0][0], mapping[1][0]
        if x not in frame or y not in frame or len({x, y, target}) != 3:
            QMessageBox.warning(self, '需要列映射', '请先选择不同的 X、Y 列，再应用派生 Z。')
            return False
        valid = np.isfinite(frame[[x, y, target]].apply(pd.to_numeric, errors='coerce').to_numpy(dtype=float)).all(axis=1)
        if valid.sum() < 3:
            QMessageBox.warning(self, '有效点不足', 'X、Y、派生 Z 同时有效的点少于 3 个，当前数据未修改。')
            return False
        fields = ('optical_overlay', 'optical_options', 'absolute_raw_df', 'derived_columns', 'worksheet_data', 'df_raw', 'manual_mask',
                  'active_idx', 'last_metrics', 'current_coeffs', 'import_info',
                  'temp_selected_mask', 'manual_delete_operations', '_manual_delete_mask_history',
                  'pending_delete_operation', 'n_filtered', 'last_sigma_summary',
                  'last_spatial_filter_summary', '_analysis_z_full', 'high_order_models',
                  '_trans_cache_key', '_trans_cache_data', 'parallel_result', '_parallel_revision')
        old = {key: getattr(self, key, None) for key in fields}
        old['import_info'] = copy.deepcopy(self.import_info)
        combos = (self.cb_x_col, self.cb_y_col, self.cb_z_col, self.cb_x_unit, self.cb_y_unit, self.cb_z_unit)
        values = [cb.currentText() for cb in combos]
        self.absolute_raw_df = frame
        self.derived_columns = copy.deepcopy(definitions)
        self.worksheet_data = copy.deepcopy(worksheet)
        self.import_info = copy.deepcopy(self.import_info)
        self.import_info['derived_columns'] = copy.deepcopy(definitions)
        self.import_info['worksheet'] = copy.deepcopy(worksheet)
        for combo in (self.cb_x_col, self.cb_y_col, self.cb_z_col):
            current = combo.currentText()
            combo.blockSignals(True)
            combo.clear()
            combo.addItems([str(c) for c in frame.columns])
            combo.setCurrentText(current)
            combo.blockSignals(False)
        self.cb_z_col.setCurrentText(target)
        self.cb_z_unit.setCurrentText(unit)
        if mapping is not None:
            for col_combo, unit_combo, (column, units) in zip(
                    (self.cb_x_col, self.cb_y_col), (self.cb_x_unit, self.cb_y_unit), mapping):
                col_combo.setCurrentText(column)
                unit_combo.setCurrentText(units)
        if self.apply_mapping(preserve_analysis_settings=True):
            return True
        for key, value in old.items():
            setattr(self, key, value)
        for combo in (self.cb_x_col, self.cb_y_col, self.cb_z_col):
            combo.blockSignals(True)
            combo.clear()
            combo.addItems([str(c) for c in self.absolute_raw_df.columns])
            combo.blockSignals(False)
        for combo, value in zip(combos, values):
            combo.setCurrentText(value)
        return False

    INSTRUMENT_SUFFIXES = BUILTIN_INSTRUMENT_SUFFIXES
    TEXT_SUFFIXES = ('.csv', '.txt', '.tsv', '.dat', '.asc', '.xyz')
    EXCEL_SUFFIXES = ('.xlsx', '.xls', '.xlsm')

    @staticmethod
    def _input_layout_label(layout_mode):
        return {
            'sensofar_plux': 'Sensofar PLUX', 'fizeau_asc': '菲索 ASC', 'fizeau_datx': '菲索 DATX',
            'point_table': 'XYZ物理坐标',
            'pixel_xy': 'Pixel XY / 像素XY',
            'height_matrix': 'Z Matrix / 高度矩阵',
            'zygo_xyz': 'Zygo XYZ（兼容）',
        }.get(str(layout_mode), 'XYZ物理坐标')

    @staticmethod
    def _input_layout_short_label(layout_mode):
        return {
            'sensofar_plux': 'PLUX', 'fizeau_asc': '菲索 ASC', 'fizeau_datx': '菲索 DATX',
            'point_table': 'XYZ',
            'pixel_xy': 'Pixel XY',
            'height_matrix': 'Z矩阵',
            'zygo_xyz': 'Zygo',
        }.get(str(layout_mode), 'XYZ')

    @staticmethod
    def _process_ui_events():
        app = QApplication.instance()
        if app is not None and QThread.currentThread() is app.thread():
            app.processEvents()

    def _read_excel_raw_cancelable(self, path, suffix, progress=None, cancel_event=None):
        """Read modern Excel rows cooperatively; retain pandas for legacy .xls."""
        self._check_cancel(cancel_event)
        if suffix == '.xls':
            frame = pd.read_excel(path, header=None, dtype=object)
            self._check_cancel(cancel_event)
            return frame
        from openpyxl import load_workbook
        workbook = load_workbook(path, read_only=True, data_only=True)
        try:
            worksheet = workbook.active
            rows = []
            total = max(1, int(worksheet.max_row or 1))
            if matrix_source.enabled(self) and self.input_layout_mode=='height_matrix':
                from ..readers.plux import check_budget
                width = int(worksheet.max_column or 1)
                check_budget(width,total,width*total,112)
            for row_no, values in enumerate(worksheet.iter_rows(values_only=True), start=1):
                if row_no % 16 == 0:
                    self._check_cancel(cancel_event)
                rows.append(values)
                if progress is not None and row_no % 500 == 0:
                    progress(min(70, 12 + int(58 * row_no / total)),
                             f"正在解析 Excel: {row_no:,}/{total:,} 行")
            self._check_cancel(cancel_event)
            return pd.DataFrame.from_records(rows)
        finally:
            workbook.close()

    def _bigfile_mode_label(self, mode_key=None):
        mode = mode_key or getattr(self, 'large_file_mode', 'standard')
        preset = self.BIGFILE_MODE_PRESETS.get(mode)
        return preset['label'] if preset else '自定义'

    def _bigfile_mode_description(self, mode_key=None):
        mode = mode_key or getattr(self, 'large_file_mode', 'standard')
        preset = self.BIGFILE_MODE_PRESETS.get(mode)
        if preset:
            return preset['description']
        return '手动参数：当前阈值、导入上限或显示上限与三档预设不完全一致。'

    def _sample_method_label(self, method=None):
        method = method or getattr(self, 'large_file_sample_method', 'file_position')
        if method == 'spatial_grid':
            return '空间网格均匀采样'
        return '文件位置均匀采样'

    def _grid_count_label(self, grid_count=None):
        grid = int(self.large_text_grid_count if grid_count is None else grid_count)
        return '自动' if grid <= 0 else f'{grid} × {grid}'

    def _matching_bigfile_mode(self, auto_sample=None, threshold_mb=None, import_limit=None,
                               display_limit=None, sample_method=None, grid_count=None,
                               matrix_analysis_threshold=None):
        auto = bool(self.auto_sample_large_text if auto_sample is None else auto_sample)
        threshold = int(self.large_text_threshold_mb if threshold_mb is None else threshold_mb)
        rows = int(self.large_text_import_limit if import_limit is None else import_limit)
        shown = int(self.display_point_limit if display_limit is None else display_limit)
        method = str(self.large_file_sample_method if sample_method is None else sample_method)
        grid = int(self.large_text_grid_count if grid_count is None else grid_count)
        matrix_limit = int(getattr(self, 'matrix_analysis_threshold', 400_000)
                           if matrix_analysis_threshold is None else matrix_analysis_threshold)
        for key, preset in self.BIGFILE_MODE_PRESETS.items():
            if (auto == bool(preset['auto_sample'])
                    and threshold == int(preset['threshold_mb'])
                    and rows == int(preset['import_limit'])
                    and shown == int(preset['display_limit'])
                    and ('file_position' if method == 'stride' else method) == str(preset.get('sample_method', 'file_position'))
                    and grid == int(preset.get('grid_count', 0))):
                if matrix_limit != int(preset.get('matrix_analysis_threshold', preset['import_limit'])):
                    continue
                return key
        return 'custom'

    def _large_text_threshold_bytes(self):
        return int(getattr(self, 'large_text_threshold_mb', self.LARGE_TEXT_FILE_BYTES // (1024 * 1024))) * 1024 * 1024

    def _large_text_import_limit(self):
        return int(getattr(self, 'large_text_import_limit', self.LARGE_TEXT_IMPORT_LIMIT))

    def _pixel_pitch_summary(self):
        return pixel_pitch_summary(self.import_info)

    def _enforce_analysis_input_cap(self, frame, *, reader='unknown'):
        """Final, reader-independent guard for the user-visible analysis cap.

        Reader-specific streaming/grid sampling remains preferred.  This guard is
        the compatibility backstop and is intentionally called at every import
        return boundary, including vendor and Excel readers.
        """
        if frame is None:
            raise ValueError(f"{reader} 未生成可分析数据。")
        if isinstance(frame, NativeMatrixSource) or self.import_info.get('native_full'):
            return frame
        source_rows = int(len(frame))
        limit = max(3, self._large_text_import_limit())
        auto = bool(getattr(self, 'auto_sample_large_text', True))
        self.import_info['auto_sample_enabled'] = auto
        self.import_info['analysis_input_limit'] = limit
        self.import_info['reader_finalize'] = str(reader)
        if not auto:
            self.import_info['analysis_cap_status'] = 'disabled'
            self.import_info['analysis_rows'] = source_rows
            self.import_info['analysis_points'] = source_rows
            self.import_info['import_rows'] = source_rows
            return frame
        if source_rows > limit:
            matrix_columns = ('_matrix_row' in frame.columns and
                              '_matrix_col' in frame.columns)
            if matrix_columns:
                rows = pd.to_numeric(frame['_matrix_row'], errors='coerce').to_numpy()
                cols = pd.to_numeric(frame['_matrix_col'], errors='coerce').to_numpy()
                finite_rc = np.isfinite(rows) & np.isfinite(cols)
                stride = max(1, int(np.ceil(np.sqrt(source_rows / limit))))
                if np.any(finite_rc):
                    selected = np.flatnonzero(
                        finite_rc &
                        (((rows - np.nanmin(rows[finite_rc])) % stride) == 0) &
                        (((cols - np.nanmin(cols[finite_rc])) % stride) == 0))
                else:
                    selected = np.array([], dtype=np.int64)
                if len(selected) < 3:
                    selected = np.linspace(0, source_rows - 1, limit, dtype=np.int64)
                elif len(selected) > limit:
                    selected = selected[np.linspace(
                        0, len(selected) - 1, limit, dtype=np.int64)]
                method_key = 'post_read_matrix_stride'
                self.import_info['topology_method'] = 'sampled_matrix8'
                self.import_info['analysis_stride_n'] = stride
                extrema_preserved = False
            else:
                selected = np.linspace(0, source_rows - 1, limit, dtype=np.int64)
                method_key = 'post_read_file_position'
                extrema_preserved = False
            frame = frame.iloc[np.unique(selected)].reset_index(drop=True)
            self.import_info.update({
                'sampled': True,
                'sample_method_key': method_key,
                'extrema_preserved': extrema_preserved,
                'sampling_trigger': 'analysis_input_hard_cap',
                'post_read_cap': True,
                'pre_cap_rows': source_rows,
                'strategy': f"{self.import_info.get('strategy', reader)} + 统一分析上限",
            })
            if self.import_info.get('source_record_rows') is None:
                self.import_info['source_record_rows'] = source_rows
            note = (f"分析输入硬上限 {limit:,}：{source_rows:,} → {len(frame):,}")
            self.import_info['notes'] = (
                f"{self.import_info.get('notes', '')} | {note}".strip(' |'))
            self.last_import_note = (
                f"{self.last_import_note}\n{note}".strip())
        self.import_info['analysis_cap_status'] = 'enforced'
        self.import_info['analysis_rows'] = int(len(frame))
        self.import_info['analysis_points'] = int(len(frame))
        self.import_info['import_rows'] = int(len(frame))
        if len(frame) > limit:
            raise AssertionError(
                f"{reader} 分析输入 {len(frame):,} 超过统一上限 {limit:,}。")
        return frame

    def _display_limit(self):
        return int(getattr(self, 'display_point_limit', self.DISPLAY_POINT_LIMIT))

    def _ensure_source_sha256(self):
        info = getattr(self, 'import_info', {}) or {}
        cached = str(info.get('source_sha256') or '').lower()
        if len(cached) == 64:
            return cached
        source_path = str(info.get('source_path') or '')
        if not source_path or not Path(source_path).is_file():
            return ''
        try:
            value = sha256_file_dialog(self, source_path).lower()
        except TaskCancelled:
            self._show_status("源文件 SHA-256 计算已取消", 5000)
            return ''
        self.import_info['source_sha256'] = value
        self._show_status(f"源文件 SHA-256 已计算: {value[:12]}…", 5000)
        return value

    @staticmethod
    def _metric_quality_from_import(import_info=None):
        info = import_info or {}
        if info.get('memory_quality'):
            from copy import deepcopy
            return deepcopy(info['memory_quality'])
        sampled = bool(info.get('sampled', False))
        if not sampled:
            return {
                'estimated': False,
                'extrema_preserved': True,
                'code': 'full',
                'label': '全量计算',
                'warning': '',
            }
        extrema_preserved = bool(info.get('extrema_preserved', False))
        if extrema_preserved:
            return {
                'estimated': True,
                'extrema_preserved': True,
                'code': 'grid_extrema',
                'label': '抽样估计（网格保留Z极值）',
                'warning': '结果基于空间网格抽样；TTV保留Z极值信息，PV/Rx/Ry仍是抽样估计。',
            }
        return {
            'estimated': True,
            'extrema_preserved': False,
            'code': 'sampled_estimate',
            'label': '抽样估计（极值未保留）',
            'warning': '文件位置/倍率抽样未保留全量极值，PV/TTV可能低估；该结果不可直接用于产线放行。',
        }

    def _current_metric_quality(self):
        return self._metric_quality_from_import(getattr(self, 'import_info', {}))

    def _confirm_estimated_metrics(self, purpose='继续'):
        quality = self._current_metric_quality()
        if not quality['estimated']:
            return True
        ret = QMessageBox.question(
            self,
            '抽样结果确认',
            f"当前结果质量：{quality['label']}\n\n{quality['warning']}\n\n是否仍要{purpose}？",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
        )
        return ret == QMessageBox.StandardButton.Yes

    def _reset_import_info(self, path=None):
        size = 0
        if path:
            try:
                size = Path(path).stat().st_size
            except Exception:
                size = 0
        self.import_info = {
            'file_size_bytes': size,
            'file_size_mb': size / (1024 * 1024) if size else 0.0,
            'source_path': str(Path(path).expanduser().resolve()) if path else '',
            'source_sha256': '',
            'strategy': '--',
            'input_layout_mode': getattr(self, 'input_layout_mode', 'point_table'),
            'input_semantics': {
                'point_table': 'xyz_physical',
                'pixel_xy': 'pixel_xy',
                'height_matrix': 'height_matrix',
                'zygo_xyz': 'pixel_xy',
            }.get(getattr(self, 'input_layout_mode', 'point_table'), 'xyz_physical'),
            'sampled': False,
            'sample_method_key': 'full',
            'extrema_preserved': True,
            'import_rows': 0,
            'source_total_rows': None,
            'source_total_rows_estimated': False,
            'source_valid_rows': None,
            'source_valid_rows_estimated': False,
            'analysis_rows': 0,
            'final_effective_rows': 0,
            'source_matrix_positions': 0,
            'original_valid_points': 0,
            'analysis_points': 0,
            'display_points': 0,
            'display_limit': self._display_limit(),
            'large_file_mode': self._bigfile_mode_label(),
            'sample_method': self._sample_method_label(),
            'grid_count': self.large_text_grid_count,
            'stride_n': self.large_text_stride_n,
            'height_matrix': False,
            'source_format': '--',
            'sampling_pitch_x_um': None,
            'sampling_pitch_y_um': None,
            'sampling_pitch_source': '--',
            'detected_camera_res_um': None,
            'missing_points': 0,
            'bad_rows': 0,
            'parser_engine': '',
            'parser_integrity_checked': False,
            'parser_integrity_status': 'not_applicable',
            'parser_fast_fallback': '',
            'z_source_field': '',
            'z_source_unit': '',
            'header_source_line': None,
            'header_confidence': 'generated',
            'header_source': 'generated',
            'header_auto_mapping': {},
            'header_unit_hints': {},
            'sampling_downgraded': False,
            'sampling_downgrade_reason': '',
            'matrix_pitch_x_um': self.height_matrix_pitch_x_um,
            'matrix_pitch_y_um': self.height_matrix_pitch_y_um,
            'matrix_z_unit': self.height_matrix_z_unit,
            'search_start_row': int(getattr(self, 'import_search_start_row', 0)),
            'matrix_requested_cols': int(getattr(self, 'height_matrix_cols', 0)),
            'matrix_requested_rows': int(getattr(self, 'height_matrix_rows', 0)),
            'input_encoding_override': str(getattr(self, 'import_encoding', 'auto')),
            'input_delimiter_override': str(getattr(self, 'import_delimiter', 'auto')),
            'topology_method': '',
            'topology_fallback_reason': '',
            'notes': ''
        }

    def _update_import_status_label(self):
        app = QApplication.instance()
        if app is not None and QThread.currentThread() is not app.thread():
            return
        if getattr(self,'matrix_panel',None) is not None and self.df_raw is None:
            self.matrix_panel.status()
            return
        info = getattr(self, 'import_info', {}) or {}
        strategy = info.get('strategy', '--')
        layout_mode = info.get('input_layout_mode', getattr(self, 'input_layout_mode', 'point_table'))
        layout_text = self._input_layout_label(layout_mode)
        file_size_mb = info.get('file_size_mb', 0.0)
        import_rows = info.get('import_rows', 0)
        display_limit = self._display_limit()
        shown = self.last_displayed_points if self.last_displayed_points else min(import_rows or 0, display_limit)
        sampled_text = '抽样' if info.get('sampled') else '全量/未抽样'
        quality = self._metric_quality_from_import(info)
        notes = info.get('notes') or ''
        valid_rows = info.get('valid_rows', None)
        valid_text = f" | 有效 {int(valid_rows):,} 点" if valid_rows is not None else ""
        missing_points = int(info.get('missing_points', 0) or 0)
        bad_rows = int(info.get('bad_rows', 0) or 0)
        issue_text = ''
        if missing_points:
            issue_text += f" | 缺测 {missing_points:,} 点"
        if bad_rows:
            issue_text += f" | 坏行 {bad_rows:,}"
        header_confidence = str(info.get('header_confidence', '') or '')
        header_line = info.get('header_source_line')
        header_text = ''
        if header_confidence:
            confidence_label = {'semantic': '语义表头', 'candidate': '候选表头',
                                'generated': '生成列名'}.get(header_confidence, header_confidence)
            header_text = f" | {confidence_label}"
            if header_line:
                header_text += f"(第{int(header_line)}行)"
        frame = getattr(self, 'df_raw', None)
        active = getattr(self, 'active_idx', None)
        final = (len(active) if active is not None and
                 getattr(self, 'last_metrics', None) is not None else None)
        text, scale_detail = scale_summary(
            info, len(frame) if frame is not None else None, final,
            len(getattr(self, '_last_xy_plot_indices', [])) if frame is not None else None,
            len(getattr(self, '_last_detail_plot_indices', [])) if frame is not None else None)
        summary_text = f'导入状态: {text}'
        pitch_text = self._pixel_pitch_summary()
        if getattr(self, '_xy_raster_status', None):
            summary_text = summary_text.split(' | XY显示')[0] + ' | XY ' + self._xy_raster_status + f' | 3D显示 {len(getattr(self, "_last_detail_plot_indices", [])):,}'
        if pitch_text:
            summary_text += ' | ' + pitch_text
        if info.get('mapping_required'):
            summary_text += ' | 已读取，待选择 X/Y/Z 列及各轴单位'
        text = summary_text
        if quality['estimated']:
            text += f" | 结果质量: {quality['label']}"
        if notes:
            text += f" | {notes}"
        if info.get('sampling_downgraded'):
            text += f" | 采样降级: {info.get('sampling_downgrade_reason', '列语义不确定')}"
        if info.get('topology_method'):
            text += f" | Topology: {info['topology_method']}"
        if info.get('topology_fallback_reason'):
            text += f" | Fallback: {info['topology_fallback_reason']}"
        parser_engine = str(info.get('parser_engine') or '')
        parser_detail = ''
        if parser_engine:
            parser_labels = {
                'pandas_c': 'pandas C fast path',
                'robust_line_parser': 'robust line parser',
                'robust_fallback': 'robust fallback',
            }
            parser_detail = f"\n解析器: {parser_labels.get(parser_engine, parser_engine)}"
            integrity = str(info.get('parser_integrity_status') or 'not_applicable')
            integrity_labels = {'passed': '通过', 'fallback': '已回退',
                                'not_applicable': '不适用'}
            parser_detail += f" | 字段完整性: {integrity_labels.get(integrity, integrity)}"
            if info.get('parser_fast_fallback'):
                parser_detail += f"\nFast path 回退原因: {info['parser_fast_fallback']}"
        if hasattr(self, 'empty_state'):
            self.empty_state.setVisible(frame is None)
        if hasattr(self, 'btn_open'):
            self.btn_open.setText("打开文件" if frame is None else "更换当前文件…")
        if hasattr(self, 'lbl_import_status'):
            if info.get('native_full'):
                summary_text = f"全量展开 {info['matrix_cols']}×{info['matrix_rows']} ｜ "+summary_text
            self.lbl_import_status.setText(summary_text)
            self.lbl_import_status.setToolTip(
                scale_detail + f'\n{layout_text} | {strategy} | 文件 {file_size_mb:.1f} MB'
                + issue_text + header_text + parser_detail + '\n' + text)
        if hasattr(self, 'btn_bigfile_settings'):
            self.btn_bigfile_settings.setText(
                f"导入策略 · {self._input_layout_short_label(layout_mode)}")
            cfg = (f"大文件策略\n"
                   f"模式: {self._bigfile_mode_label()}\n"
                   f"自动抽样: {'开启' if self.auto_sample_large_text else '关闭'}\n"
                   f"采样方式: {self._sample_method_label()}\n"
                   f"空间网格数: {self._grid_count_label()}\n"
                   f"触发阈值: {self.large_text_threshold_mb} MB\n"
                   f"导入上限: {self.large_text_import_limit:,} 行\n"
                   f"显示上限: {self.display_point_limit:,} 点\n\n{text}")
            self.btn_bigfile_settings.setToolTip(cfg + '\n' + scale_detail)

    def _on_display_limit_changed(self):
        self.import_info['display_limit'] = self._display_limit()
        self._update_import_status_label()
        if self.df_raw is not None and self.active_idx is not None:
            self.update_plots_only()

    def show_bigfile_settings_dialog(self):
        """V3.5.1: 大文件导入/显示策略弹窗。
        正常界面只保留右侧工具条按钮，避免占用左侧主控区。"""
        dlg = QDialog(self)
        dlg.setWindowTitle("文件导入 / 显示策略")
        dlg.setObjectName("importSettings")
        available = self.screen().availableGeometry()
        width, height = min(760, available.width() - 32), min(640, available.height() - 32)
        dlg.setMinimumSize(min(620, width), min(480, height))
        dlg.resize(width, height)
        dlg.setStyleSheet("""
            #importSettings { background: #f3f2f1; }
            #importSettings QGroupBox { background: white; border: 1px solid #e1e4e7; border-radius: 8px; margin-top: 18px; padding-top: 10px; }
            #importSettings QGroupBox::title { subcontrol-origin: margin; left: 12px; color: #2c3742; }
            #importSettings QLabel { font-size: 13px; }
            #importSettings QComboBox, #importSettings QSpinBox, #importSettings QDoubleSpinBox { min-height: 24px; }
        """)
        dialog_layout = QVBoxLayout(dlg)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        content = QWidget()
        layout = QVBoxLayout(content)
        layout.setContentsMargins(0, 0, 0, 0)
        scroll.setWidget(content)
        dialog_layout.addWidget(scroll, 1)

        layout_group = QGroupBox("文件数据布局")
        layout_grid = QGridLayout(layout_group)
        layout_grid.addWidget(QLabel("导入类型:"), 0, 0)
        cb_input_layout = NoWheelComboBox()
        cb_input_layout.addItem("XYZ 物理坐标", "point_table")
        cb_input_layout.addItem("Pixel XY / 像素XY", "pixel_xy")
        cb_input_layout.addItem("Z Matrix / 高度矩阵", "height_matrix")
        cb_input_layout.addItem("Zygo XYZ（兼容）", "zygo_xyz")
        cb_input_layout.addItem('Sensofar PLUX（高度＋图像）', 'sensofar_plux')
        cb_input_layout.addItem('菲索 ASC（相位＋强度图）', 'fizeau_asc')
        cb_input_layout.addItem('菲索 DATX（高度＋强度图）', 'fizeau_datx')
        layout_index = cb_input_layout.findData(getattr(self, 'input_layout_mode', 'point_table'))
        cb_input_layout.setCurrentIndex(layout_index if layout_index >= 0 else 0)
        cb_input_layout.setToolTip(
            "XYZ物理坐标：X/Y为真实物理坐标。\n"
            "Pixel XY：X/Y为像素序号，使用Pitch和Origin生成物理坐标。\n"
            "Z Matrix：主体为二维高度数组。\n"
            "Zygo XYZ：旧Recipe兼容入口，内部使用Pixel XY标准化管线。")
        layout_grid.addWidget(cb_input_layout, 0, 1)
        layout_note = QLabel("此选择会自动记忆，后续导入沿用；更换数据类型时再修改。")
        layout_note.setWordWrap(True)
        layout_note.setStyleSheet("color: #7f8c8d; font-size: 11px;")
        layout_grid.addWidget(layout_note, 1, 0, 1, 2)
        layout_grid.addWidget(QLabel("正文搜索起始行:"), 2, 0)
        spin_search_start = NoWheelSpinBox()
        spin_search_start.setRange(0, 10_000_000)
        spin_search_start.setSpecialValueText("自动")
        spin_search_start.setValue(int(getattr(self, 'import_search_start_row', 0)))
        spin_search_start.setToolTip(
            "0=自动。从指定物理文本行开始搜索正文；此前各行不参与正文识别。"
            "行号从1开始；Excel文件对应工作表行。")
        layout_grid.addWidget(spin_search_start, 2, 1)
        layout.addWidget(layout_group)

        group = QGroupBox("分析输入与抽样")
        group.setObjectName("analysisSamplingGroup")
        grid = QGridLayout(group)

        chk_auto = QCheckBox("自动抽样分析")
        chk_auto.setChecked(self.auto_sample_large_text)
        chk_auto.setToolTip("开启后，超过阈值的TXT/CSV/ASC/XYZ等文本文件不会全量读入，而是按设定采样方式预抽样，避免大文件卡死。")
        grid.addWidget(chk_auto, 0, 0, 1, 2)

        grid.addWidget(QLabel("策略模式:"), 1, 0)
        cb_mode = NoWheelComboBox()
        for key in ('fast', 'standard', 'precise'):
            cb_mode.addItem(f"{self.BIGFILE_MODE_PRESETS[key]['label']}模式", key)
        cb_mode.addItem("自定义", "custom")
        current_mode = self._matching_bigfile_mode()
        mode_idx = cb_mode.findData(current_mode)
        cb_mode.setCurrentIndex(mode_idx if mode_idx >= 0 else cb_mode.findData("custom"))
        cb_mode.setToolTip("快速更流畅，标准为默认推荐，精确保留更多点但会更慢。")
        grid.addWidget(cb_mode, 1, 1)

        mode_note = QLabel(self._bigfile_mode_description(current_mode))
        mode_note.setWordWrap(True)
        mode_note.setStyleSheet("color: #7f8c8d; font-size: 11px;")
        grid.addWidget(mode_note, 2, 0, 1, 2)

        grid.addWidget(QLabel("采样方式:"), 3, 0)
        cb_sample_method = NoWheelComboBox()
        cb_sample_method.addItem("文件位置均匀采样", "file_position")
        cb_sample_method.addItem("空间网格均匀采样", "spatial_grid")
        current_method = getattr(self, 'large_file_sample_method', 'file_position')
        if current_method == 'stride':
            current_method = 'file_position'
        sample_idx = cb_sample_method.findData(current_method)
        cb_sample_method.setCurrentIndex(sample_idx if sample_idx >= 0 else 0)
        cb_sample_method.setToolTip("文件位置采样按文件字节位置均匀抽取有效行，优先流畅；空间网格采样按 X/Y 分格，每格保留代表点、Z最小点和Z最大点。")
        grid.addWidget(cb_sample_method, 3, 1)

        grid.addWidget(QLabel("空间网格数:"), 4, 0)
        spin_grid = NoWheelSpinBox()
        spin_grid.setRange(0, 2000)
        spin_grid.setSingleStep(10)
        spin_grid.setSpecialValueText("自动")
        spin_grid.setValue(int(getattr(self, 'large_text_grid_count', 0)))
        spin_grid.setToolTip("0=自动按导入上限计算；自定义时表示 X/Y 单边网格数，例如 300 表示 300×300。每格最多保留3个点。")
        grid.addWidget(spin_grid, 4, 1)

        grid.addWidget(QLabel("触发阈值(MB):"), 5, 0)
        spin_mb = NoWheelSpinBox()
        spin_mb.setRange(1, 4096)
        spin_mb.setValue(int(self.large_text_threshold_mb))
        spin_mb.setToolTip("文件大小达到该阈值时触发预抽样导入。V3.9.2 默认64MB，优先保证流畅。")
        grid.addWidget(spin_mb, 5, 1)

        grid.addWidget(QLabel("导入上限(行):"), 6, 0)
        spin_import = NoWheelSpinBox()
        spin_import.setRange(10000, 5000000)
        spin_import.setSingleStep(50000)
        spin_import.setValue(int(self.large_text_import_limit))
        spin_import.setToolTip("超大文本预抽样最多导入的行数。注意：该上限影响后续拟合/滤波指标。")
        grid.addWidget(spin_import, 6, 1)

        grid.addWidget(QLabel("矩阵分析触发点数:"), 12, 0)
        spin_matrix_threshold = NoWheelSpinBox()
        spin_matrix_threshold.setRange(10_000, 10_000_000)
        spin_matrix_threshold.setSingleStep(50_000)
        spin_matrix_threshold.setValue(int(getattr(self, 'matrix_analysis_threshold', 400_000)))
        spin_matrix_threshold.setToolTip(
            "Z矩阵有效点数超过该值时，即使文件未达到MB阈值也会先抽样再生成XYZ。")
        grid.addWidget(spin_matrix_threshold, 12, 1)

        grid.addWidget(QLabel("3D/剖面上限(点):"), 7, 0)
        spin_display = NoWheelSpinBox()
        spin_display.setRange(5000, 1000000)
        spin_display.setSingleStep(5000)
        spin_display.setValue(int(self.display_point_limit))
        spin_display.setToolTip("仅限制右侧绘图显示点数，不改变已导入数据和Rx/Ry/PV/TTV计算。")
        grid.addWidget(spin_display, 7, 1)

        grid.addWidget(QLabel("X 采样间距 (µm/点):"), 8, 0)
        spin_pitch_x = NoWheelDoubleSpinBox()
        spin_pitch_x.setDecimals(4)
        spin_pitch_x.setRange(0.0001, 1e6)
        spin_pitch_x.setValue(float(self.height_matrix_pitch_x_um))
        spin_pitch_x.setToolTip("Z矩阵与Zygo XYZ使用该X方向点间距生成实际物料坐标；普通点表不使用。")
        grid.addWidget(spin_pitch_x, 8, 1)

        grid.addWidget(QLabel("Y 采样间距 (µm/点):"), 9, 0)
        spin_pitch_y = NoWheelDoubleSpinBox()
        spin_pitch_y.setDecimals(4)
        spin_pitch_y.setRange(0.0001, 1e6)
        spin_pitch_y.setValue(float(self.height_matrix_pitch_y_um))
        spin_pitch_y.setToolTip("Z矩阵与Zygo XYZ使用该Y方向点间距生成实际物料坐标；普通点表不使用。")
        grid.addWidget(spin_pitch_y, 9, 1)

        grid.addWidget(QLabel("矩阵Z默认单位:"), 10, 0)
        cb_matrix_z_unit = NoWheelComboBox()
        cb_matrix_z_unit.addItems(["µm", "mm"])
        cb_matrix_z_unit.setCurrentText(self.height_matrix_z_unit)
        cb_matrix_z_unit.setToolTip("高度矩阵表头未写 Z Unit 时使用；若表头写明 um/mm，会优先采用表头。")
        grid.addWidget(cb_matrix_z_unit, 10, 1)

        grid.addWidget(QLabel("矩阵列数:"), 13, 0)
        spin_matrix_cols = NoWheelSpinBox()
        spin_matrix_cols.setRange(0, 100000)
        spin_matrix_cols.setSpecialValueText("自动")
        spin_matrix_cols.setValue(int(getattr(self, 'height_matrix_cols', 0)))
        spin_matrix_cols.setToolTip("0=由表头或固定分隔符推断；格式存在歧义时可填写真实矩阵列数。")
        grid.addWidget(spin_matrix_cols, 13, 1)

        advanced_group = QGroupBox("高级解析覆盖")
        advanced_outer = QVBoxLayout(advanced_group)
        advanced_outer.setContentsMargins(0, 0, 0, 0)
        advanced_toggle = QToolButton()
        advanced_toggle.setText("展开高级解析覆盖（Auto优先使用可靠表头）")
        advanced_toggle.setCheckable(True)
        self._set_disclosure(advanced_toggle, False)
        advanced_toggle.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        advanced_outer.addWidget(advanced_toggle)
        advanced_body = QWidget()
        advanced_body.setObjectName("advancedParsingBody")
        advanced_body.setVisible(False)
        advanced = QGridLayout(advanced_body)
        advanced_outer.addWidget(advanced_body)
        advanced.addWidget(QLabel("编码:"), 0, 0)
        cb_encoding = NoWheelComboBox()
        for label, value in (("Auto", "auto"), ("UTF-8-SIG", "utf-8-sig"),
                             ("GBK", "gbk"), ("UTF-16", "utf-16"),
                             ("Latin-1", "latin-1")):
            cb_encoding.addItem(label, value)
        cb_encoding.setCurrentIndex(max(0, cb_encoding.findData(
            getattr(self, 'import_encoding', 'auto'))))
        advanced.addWidget(cb_encoding, 0, 1)
        advanced.addWidget(QLabel("分隔符:"), 1, 0)
        cb_delimiter = NoWheelComboBox()
        for label, value in (("Auto", "auto"), ("逗号", ","), ("Tab", "\t"),
                             ("分号", ";"), ("中文分号", "；"),
                             ("竖线", "|"), ("空白", "whitespace")):
            cb_delimiter.addItem(label, value)
        cb_delimiter.setCurrentIndex(max(0, cb_delimiter.findData(
            getattr(self, 'import_delimiter', 'auto'))))
        advanced.addWidget(cb_delimiter, 1, 1)

        column_spins = []
        for row, (label, attr) in enumerate((('X / Pixel X列号:', 'import_x_col'),
                                             ('Y / Pixel Y列号:', 'import_y_col'),
                                             ('Z列号:', 'import_z_col')), start=2):
            advanced.addWidget(QLabel(label), row, 0)
            spin = NoWheelSpinBox(); spin.setRange(0, 100_000)
            spin.setSpecialValueText("自动")
            spin.setValue(int(getattr(self, attr, 0)))
            advanced.addWidget(spin, row, 1); column_spins.append(spin)

        unit_combos = []
        for row, (label, attr) in enumerate((('X单位:', 'import_x_unit'),
                                             ('Y单位:', 'import_y_unit'),
                                             ('Z单位:', 'import_z_unit')), start=5):
            advanced.addWidget(QLabel(label), row, 0)
            combo = NoWheelComboBox(); combo.addItems(['auto', 'mm', 'µm', 'nm'])
            combo.setCurrentText(str(getattr(self, attr, 'auto')))
            advanced.addWidget(combo, row, 1); unit_combos.append(combo)

        advanced.addWidget(QLabel("Pixel Origin X/Y:"), 8, 0)
        origin_row = QHBoxLayout()
        spin_origin_x = NoWheelDoubleSpinBox(); spin_origin_x.setRange(-1e9, 1e9)
        spin_origin_y = NoWheelDoubleSpinBox(); spin_origin_y.setRange(-1e9, 1e9)
        spin_origin_x.setValue(float(getattr(self, 'pixel_origin_x', 0.0)))
        spin_origin_y.setValue(float(getattr(self, 'pixel_origin_y', 0.0)))
        origin_row.addWidget(spin_origin_x); origin_row.addWidget(spin_origin_y)
        advanced.addLayout(origin_row, 8, 1)

        advanced.addWidget(QLabel("Pitch来源:"), 9, 0)
        cb_pitch_source = NoWheelComboBox()
        cb_pitch_source.addItem("Auto（可靠文件值优先）", "auto")
        cb_pitch_source.addItem("手动输入", "manual")
        cb_pitch_source.setCurrentIndex(max(0, cb_pitch_source.findData(
            getattr(self, 'pitch_source', 'auto'))))
        advanced.addWidget(cb_pitch_source, 9, 1)
        advanced.addWidget(QLabel("矩阵行数:"), 10, 0)
        spin_matrix_rows = NoWheelSpinBox(); spin_matrix_rows.setRange(0, 100_000)
        spin_matrix_rows.setSpecialValueText("自动")
        spin_matrix_rows.setValue(int(getattr(self, 'height_matrix_rows', 0)))
        advanced.addWidget(spin_matrix_rows, 10, 1)
        layout.addWidget(advanced_group)

        def toggle_advanced(checked):
            advanced_body.setVisible(checked)
            self._set_disclosure(advanced_toggle, checked)

        advanced_toggle.toggled.connect(toggle_advanced)

        applying_preset = {'active': False}

        def set_mode_index(mode_key):
            idx = cb_mode.findData(mode_key)
            if idx >= 0 and cb_mode.currentIndex() != idx:
                cb_mode.setCurrentIndex(idx)

        def sync_mode_from_values(*_args):
            if applying_preset['active']:
                return
            mode_key = self._matching_bigfile_mode(chk_auto.isChecked(), spin_mb.value(),
                                                   spin_import.value(), spin_display.value(),
                                                   cb_sample_method.currentData(), spin_grid.value(),
                                                   spin_matrix_threshold.value())
            set_mode_index(mode_key)
            mode_note.setText(self._bigfile_mode_description(mode_key))

        def apply_preset_from_combo(*_args):
            mode_key = cb_mode.currentData()
            preset = self.BIGFILE_MODE_PRESETS.get(mode_key)
            if not preset:
                mode_note.setText(self._bigfile_mode_description('custom'))
                return
            applying_preset['active'] = True
            try:
                chk_auto.setChecked(bool(preset['auto_sample']))
                idx = cb_sample_method.findData(str(preset.get('sample_method', 'file_position')))
                cb_sample_method.setCurrentIndex(idx if idx >= 0 else 0)
                spin_grid.setValue(int(preset.get('grid_count', 0)))
                spin_mb.setValue(int(preset['threshold_mb']))
                spin_import.setValue(int(preset['import_limit']))
                spin_matrix_threshold.setValue(int(preset['matrix_analysis_threshold']))
                spin_display.setValue(int(preset['display_limit']))
            finally:
                applying_preset['active'] = False
            mode_note.setText(self._bigfile_mode_description(mode_key))

        def update_grid_enabled(*_args):
            spin_grid.setEnabled(cb_sample_method.currentData() == 'spatial_grid')
            sync_mode_from_values()

        origin_label = advanced.itemAtPosition(8, 0).widget()
        pitch_source_label = advanced.itemAtPosition(9, 0).widget()
        threshold_label = grid.itemAtPosition(12, 0).widget()
        format_rows = [(spin_pitch_x, grid.itemAtPosition(8, 0).widget()),
                       (spin_pitch_y, grid.itemAtPosition(9, 0).widget()),
                       (cb_matrix_z_unit, grid.itemAtPosition(10, 0).widget()),
                       (spin_matrix_cols, grid.itemAtPosition(13, 0).widget()),
                       (spin_matrix_rows, advanced.itemAtPosition(10, 0).widget())]

        def update_layout_controls(*_args):
            mode = str(cb_input_layout.currentData())
            uses_pitch = mode in ('pixel_xy', 'height_matrix', 'zygo_xyz')
            manual_pitch = uses_pitch and cb_pitch_source.currentData() == 'manual'
            spin_pitch_x.setEnabled(manual_pitch)
            spin_pitch_y.setEnabled(manual_pitch)
            cb_matrix_z_unit.setEnabled(mode == 'height_matrix')
            spin_search_start.setEnabled(mode != 'zygo_xyz')
            spin_matrix_cols.setEnabled(mode == 'height_matrix')
            spin_matrix_rows.setEnabled(mode == 'height_matrix')
            spin_origin_x.setEnabled(mode == 'pixel_xy')
            spin_origin_y.setEnabled(mode == 'pixel_xy')
            spin_origin_x.setVisible(mode == 'pixel_xy')
            spin_origin_y.setVisible(mode == 'pixel_xy')
            origin_label.setVisible(mode == 'pixel_xy')
            cb_pitch_source.setVisible(uses_pitch)
            pitch_source_label.setVisible(uses_pitch)
            spin_matrix_threshold.setVisible(mode == 'height_matrix')
            threshold_label.setVisible(mode == 'height_matrix')
            for control, label in format_rows:
                control.setVisible(control.isEnabled())
                label.setVisible(control.isEnabled())

        cb_mode.currentIndexChanged.connect(apply_preset_from_combo)
        cb_input_layout.currentIndexChanged.connect(update_layout_controls)
        cb_pitch_source.currentIndexChanged.connect(update_layout_controls)
        cb_pitch_source.setToolTip('Auto 只使用可靠文件校准值；未识别到 X/Y Pitch 时要求手动补充，不使用历史默认值。')
        chk_auto.toggled.connect(sync_mode_from_values)
        cb_sample_method.currentIndexChanged.connect(update_grid_enabled)
        spin_grid.valueChanged.connect(sync_mode_from_values)
        spin_mb.valueChanged.connect(sync_mode_from_values)
        spin_import.valueChanged.connect(sync_mode_from_values)
        spin_matrix_threshold.valueChanged.connect(sync_mode_from_values)
        spin_display.valueChanged.connect(sync_mode_from_values)
        update_grid_enabled()
        update_layout_controls()

        note = QLabel(
            "说明：启用自动抽样后，文件大小达到触发阈值，或识别记录数超过导入上限，"
            "任一条件成立都会抽样。文件位置采样优先保证流畅；空间网格采样会保留代表点和"
            "Z极值。导入上限影响参与分析的数据量，显示上限只影响绘图。策略修改从下一次导入生效。")
        note.setWordWrap(True)
        note.setStyleSheet("color: #7f8c8d; font-size: 11px;")
        mode = NoWheelComboBox()
        for title,key in [('自动（超大 PLUX 抽样）','auto'),('全量计算','full'),('抽样计算','sample')]:
            mode.addItem(title,key)
        mode.setCurrentIndex(max(0,mode.findData(getattr(self,'matrix_mode','auto'))))
        mode.setObjectName('matrixComputeMode')
        mode.setToolTip('自动模式下超过 6400 万像素的 PLUX 按导入上限抽样，可能遗漏极值。全量计算保留所有有效点。大矩阵使用分块计算，仅支持矩形 ROI 和基本姿态。抽样沿用原上限。')
        mode.currentIndexChanged.connect(lambda: chk_auto.setChecked(True) if mode.currentData()=='sample' else None)
        grid.addWidget(QLabel('矩阵计算模式'),15,0)
        grid.addWidget(mode,15,1)
        axes = QCheckBox('使用首行 / 首列作为实际 XY 坐标（未注明单位按 mm）')
        axes.setObjectName('matrixPhysicalAxes')
        axes.setChecked(getattr(self,'matrix_axes',False))
        grid.addWidget(axes,16,0,1,2)
        grid.addWidget(note, 17, 0, 1, 2)
        layout.addWidget(group)

        status = QLabel(self.lbl_import_status.text() if hasattr(self, 'lbl_import_status') else "导入状态: --")
        status.setWordWrap(True)
        status.setStyleSheet("color: #7f8c8d; font-size: 11px;")
        layout.addWidget(status)

        # Reuse the existing controls and acceptance path in four compact pages.
        settings_tabs = QTabWidget()
        settings_tabs.setObjectName("importSettingsTabs")
        pages = []
        for title in ("数据布局", "分析抽样", "显示", "高级解析"):
            page = QWidget()
            page_layout = QVBoxLayout(page)
            page_layout.setContentsMargins(12, 12, 12, 12)
            page_layout.setSpacing(14)
            page_scroll = QScrollArea()
            page_scroll.setWidgetResizable(True)
            page_scroll.setFrameShape(QFrame.Shape.NoFrame)
            page_scroll.setWidget(page)
            settings_tabs.addTab(page_scroll, title)
            pages.append(page_layout)
        display_group = QGroupBox("绘图显示")
        display_grid = QGridLayout(display_group)

        def move_row(source, row, target, destination):
            for index in range(source.count() - 1, -1, -1):
                current_row, column, row_span, column_span = source.getItemPosition(index)
                if current_row != row:
                    continue
                item = source.takeAt(index)
                if item.widget() is not None:
                    target.addWidget(item.widget(), destination, column, row_span, column_span)
                elif item.layout() is not None:
                    target.addLayout(item.layout(), destination, column, row_span, column_span)

        for old_row, new_row in ((8, 3), (9, 4), (10, 5), (13, 6)):
            move_row(grid, old_row, layout_grid, new_row)
        move_row(grid, 7, display_grid, 0)
        for old_row, new_row in ((8, 7), (9, 8), (10, 9)):
            move_row(advanced, old_row, layout_grid, new_row)
        for form in (layout_grid, grid, display_grid, advanced):
            form.setContentsMargins(14, 12, 14, 14)
            form.setColumnMinimumWidth(0, 156)
            form.setColumnStretch(1, 1)
            form.setHorizontalSpacing(12)
            form.setVerticalSpacing(12)
        for explanation in (layout_note, mode_note, note, status):
            explanation.setStyleSheet("color: #64748b; font-size: 12px;")
        pages[0].addWidget(layout_group)
        pages[1].addWidget(group)
        pages[2].addWidget(display_group)
        pages[2].addWidget(status)
        pages[3].addWidget(advanced_group)
        advanced_toggle.setChecked(True)
        advanced_toggle.hide()
        for page_layout in pages:
            page_layout.addStretch()
        for name, control in (("inputLayout", cb_input_layout), ("pitchX", spin_pitch_x),
                              ("pitchY", spin_pitch_y), ("matrixZUnit", cb_matrix_z_unit),
                              ("bodyStart", spin_search_start)):
            control.setObjectName(name)
        dialog_layout.removeWidget(scroll)
        scroll.hide()
        dialog_layout.insertWidget(0, settings_tabs, 1)
        update_layout_controls()

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.button(QDialogButtonBox.StandardButton.Ok).setText("确定")
        buttons.button(QDialogButtonBox.StandardButton.Cancel).setText("取消")
        buttons.accepted.connect(dlg.accept)
        buttons.rejected.connect(dlg.reject)
        dialog_layout.addWidget(buttons)

        if dlg.exec() == QDialog.DialogCode.Accepted:
            old_display_limit = self.display_point_limit
            self.input_layout_mode = str(cb_input_layout.currentData())
            self.settings.setValue(
                "input_layout_mode", self.input_layout_mode)
            self.auto_sample_large_text = chk_auto.isChecked()
            self.large_file_sample_method = str(cb_sample_method.currentData())
            self.large_text_grid_count = int(spin_grid.value())
            self.large_text_threshold_mb = int(spin_mb.value())
            self.large_text_import_limit = int(spin_import.value())
            self.matrix_mode = mode.currentData()
            if self.matrix_mode=='sample':
                self.auto_sample_large_text = True
            self.matrix_axes = axes.isChecked()
            self.settings.setValue('matrix_mode',self.matrix_mode)
            self.settings.setValue('matrix_axes',self.matrix_axes)
            self.matrix_analysis_threshold = int(spin_matrix_threshold.value())
            self.display_point_limit = int(spin_display.value())
            self.height_matrix_pitch_x_um = float(spin_pitch_x.value())
            self.height_matrix_pitch_y_um = float(spin_pitch_y.value())
            self.height_matrix_z_unit = str(cb_matrix_z_unit.currentText())
            self.import_search_start_row = int(spin_search_start.value())
            self.height_matrix_cols = int(spin_matrix_cols.value())
            self.height_matrix_rows = int(spin_matrix_rows.value())
            self.import_encoding = str(cb_encoding.currentData())
            self.import_delimiter = str(cb_delimiter.currentData())
            self.import_x_col, self.import_y_col, self.import_z_col = (
                int(spin.value()) for spin in column_spins)
            self.import_x_unit, self.import_y_unit, self.import_z_unit = (
                str(combo.currentText()) for combo in unit_combos)
            self.pixel_origin_x = float(spin_origin_x.value())
            self.pixel_origin_y = float(spin_origin_y.value())
            self.pitch_source = str(cb_pitch_source.currentData())
            self.settings.setValue("pitch_source", self.pitch_source)
            self.large_file_mode = self._matching_bigfile_mode()
            self.import_info['display_limit'] = self.display_point_limit
            self.import_info['large_file_mode'] = self._bigfile_mode_label()
            self.import_info['sample_method'] = self._sample_method_label()
            self.import_info['grid_count'] = self.large_text_grid_count
            self.import_info['stride_n'] = self.large_text_stride_n
            self.import_info['matrix_pitch_x_um'] = self.height_matrix_pitch_x_um
            self.import_info['matrix_pitch_y_um'] = self.height_matrix_pitch_y_um
            self.import_info['matrix_z_unit'] = self.height_matrix_z_unit
            self.import_info['search_start_row'] = self.import_search_start_row
            self.import_info['matrix_requested_cols'] = self.height_matrix_cols
            self.import_info['input_layout_mode'] = self.input_layout_mode
            self._update_import_status_label()
            if old_display_limit != self.display_point_limit and self.df_raw is not None and self.active_idx is not None:
                self.update_plots_only()
            layout_text = self._input_layout_label(self.input_layout_mode)
            self._show_status(f"文件导入策略已更新：{layout_text}", 5000)

    @staticmethod
    def _detect_sep_from_line(line):
        return detect_delimiter(line)

    def _encoding_candidates(self):
        selected = str(getattr(self, 'import_encoding', 'auto') or 'auto')
        if selected != 'auto':
            return (selected,)
        return ('utf-8-sig', 'gbk', 'utf-16', 'latin-1')

    def _delimiter_override(self):
        selected = str(getattr(self, 'import_delimiter', 'auto') or 'auto')
        if selected == 'auto':
            return None
        return r'\s+' if selected == 'whitespace' else selected

    def _configured_start_line(self, layout_mode):
        if layout_mode == 'zygo_xyz':
            return 0
        return max(0, int(getattr(self, 'import_search_start_row', 0) or 0) - 1)

    @staticmethod
    def _split_text_line(line, sep):
        line = re.sub(r'(?i)\bno\s+data\b', 'NoData', str(line))
        return tokenize_delimited_line(line, sep)

    @staticmethod
    def _split_matrix_line(line, sep):
        """Split one fixed-grid row without moving logical matrix columns."""
        return tokenize_delimited_line(line, sep)

    @classmethod
    def _normalize_matrix_tokens(cls, tokens, expected_cols=None,
                                 value_start=0, trailing_terminator=False):
        values = list(tokens)
        if trailing_terminator and values and cls._is_missing_token(values[-1]):
            values.pop()
        values = values[int(value_start):]
        if expected_cols is not None:
            expected = int(expected_cols)
            if len(values) < expected:
                values.extend([''] * (expected - len(values)))
            elif len(values) > expected:
                extras = values[expected:]
                if all(cls._is_missing_token(token) for token in extras):
                    values = values[:expected]
                else:
                    raise ValueError(
                        f"Z Matrix 实际逻辑列数 {len(values)} 与预期 {expected} 不一致；"
                        "超出列包含非空数据。")
        return values

    @staticmethod
    def _check_cancel(cancel_event):
        if cancel_event is not None and cancel_event.is_set():
            raise TaskCancelled()

    @staticmethod
    def _trim_trailing_empty_tokens(tokens):
        values = list(tokens)
        while values and not str(values[-1]).strip():
            values.pop()
        return values

    @classmethod
    def _is_missing_token(cls, value):
        token = ' '.join(str(value).strip().casefold().split())
        return not token or token in _NORMALIZED_MISSING_TOKENS

    @classmethod
    def _is_float_token(cls, value):
        try:
            float(str(value))
            return True
        except (TypeError, ValueError):
            return False

    @classmethod
    def _is_float_or_missing_token(cls, value):
        if cls._is_missing_token(value):
            return True
        return cls._is_float_token(value)

    @classmethod
    def _looks_like_numeric_text_row(cls, tokens):
        if len(tokens) < 2:
            return False
        numeric_count = sum(cls._is_float_token(t) for t in tokens)
        return numeric_count >= 2 and all(cls._is_float_or_missing_token(t) for t in tokens)

    @classmethod
    def _looks_like_matrix_row(cls, tokens, expected_cols=None,
                               allow_all_missing=False):
        if not tokens or len(tokens) < 2:
            return False
        width = int(expected_cols or len(tokens))
        minimum_numeric = (1 if expected_cols is not None else
                           (2 if width <= 10 else min(16, max(3, width // 20))))
        numeric_count = 0
        for token in tokens:
            if cls._is_float_token(token):
                numeric_count += 1
            elif not cls._is_missing_token(token):
                return False
        return (numeric_count >= minimum_numeric
                or (allow_all_missing and numeric_count == 0))

    @classmethod
    def _looks_like_matrix_coordinate_header(cls, tokens, expected_cols):
        if expected_cols is None or not tokens or not cls._is_missing_token(tokens[0]):
            return False
        coordinate_tokens = list(tokens[1:])
        if coordinate_tokens and cls._is_missing_token(coordinate_tokens[-1]):
            coordinate_tokens.pop()
        if len(coordinate_tokens) != int(expected_cols):
            return False
        values = [cls._token_to_float(token) for token in coordinate_tokens]
        return cls._regular_numeric_sequence(values)

    @classmethod
    def _matrix_row_to_float(cls, tokens, ncols, minimum_numeric=1,
                             allow_all_missing=False):
        """Convert one matrix row in a single pass, returning None for bad rows."""
        if len(tokens) < int(ncols):
            return None
        try:
            # NumPy converts ordinary numeric (including quoted CSV) rows in C.
            # The established token parser remains authoritative for missing values.
            values = np.asarray(tokens[:int(ncols)], dtype=float)
            if np.any(np.isfinite(values)):
                return values
        except (TypeError, ValueError):
            pass
        values = np.empty(int(ncols), dtype=float)
        numeric_count = 0
        for index in range(int(ncols)):
            token = tokens[index]
            if cls._is_missing_token(token):
                values[index] = np.nan
                continue
            try:
                values[index] = float(token)
            except (TypeError, ValueError):
                return None
            numeric_count += 1
        return values if (numeric_count >= int(minimum_numeric)
                          or (allow_all_missing and numeric_count == 0)) else None

    @classmethod
    def _looks_like_point_record_row(cls, tokens):
        """XYZ point records may contain extra text fields such as probe or quality."""
        if len(tokens) < 3:
            return False
        return sum(cls._is_float_token(t) for t in tokens) >= 3

    @classmethod
    def _looks_like_pixel_record_row(cls, tokens):
        """Pixel records remain part of the raster when Z is an explicit missing token."""
        if len(tokens) < 3:
            return False
        numeric = sum(cls._is_float_token(token) for token in tokens)
        missing = sum(cls._is_missing_token(token) for token in tokens)
        return numeric >= 2 and numeric + missing >= 3

    @staticmethod
    def _normalize_header_label(value):
        """Normalize only for matching; the original label is kept for the UI."""
        text = unicodedata.normalize('NFKC', str(value).replace('\ufeff', '').strip())
        text = text.replace('µ', 'u').replace('μ', 'u').lower()
        text = re.sub(r'[\[\](){}_/\\-]+', ' ', text)
        return re.sub(r'\s+', ' ', text).strip()

    @classmethod
    def _header_axis_kind(cls, value):
        normalized = cls._normalize_header_label(value)
        compact = re.sub(r'[^a-z0-9\u4e00-\u9fff]+', '', normalized)
        words = set(re.findall(r'[a-z]+|[\u4e00-\u9fff]+', normalized))

        def axis_match(axis):
            if compact in (axis, f'{axis}mm', f'{axis}um', f'{axis}nm'):
                return True
            if f'{axis}坐标' in compact or f'坐标{axis}' in compact:
                return True
            return axis in words and bool(words & {'pos', 'position', 'coordinate', 'coord'})

        if axis_match('x'):
            return 'x'
        if axis_match('y'):
            return 'y'
        if axis_match('z'):
            return 'z'
        if any(term in compact for term in ('height', 'thickness', '厚度', '高度')):
            return 'z'
        return None

    @classmethod
    def _header_unit_hint(cls, value):
        normalized = cls._normalize_header_label(value)
        compact = re.sub(r'[^a-z0-9]+', '', normalized)
        if re.search(r'(^|\W)nm($|\W)', normalized) or compact.endswith('nm'):
            return 'nm'
        if re.search(r'(^|\W)um($|\W)', normalized) or compact.endswith('um'):
            return 'µm'
        if re.search(r'(^|\W)mm($|\W)', normalized) or compact.endswith('mm'):
            return 'mm'
        return None

    @classmethod
    def _header_semantics(cls, tokens):
        axis_candidates = {'x': [], 'y': [], 'z': []}
        unit_hints = {}
        for index, token in enumerate(tokens):
            axis = cls._header_axis_kind(token)
            if axis:
                axis_candidates[axis].append(index)
                unit = cls._header_unit_hint(token)
                if unit:
                    unit_hints[axis] = unit
        mapping = {
            axis: indices[0]
            for axis, indices in axis_candidates.items()
            if len(indices) == 1
        }
        unambiguous = len(mapping) == 3 and len(set(mapping.values())) == 3
        return {
            'mapping': mapping,
            'unit_hints': unit_hints,
            'unambiguous': unambiguous,
            'axis_candidates': axis_candidates,
        }

    @classmethod
    def _pixel_header_semantics(cls, tokens):
        candidates = {'x': [], 'y': [], 'z': []}
        unit_hints = {}
        for index, token in enumerate(tokens):
            normalized = cls._normalize_header_label(token)
            compact = re.sub(r'[^a-z0-9\u4e00-\u9fff]+', '', normalized)
            if compact in {'pixelx', 'xpixel', 'xindex', 'column', 'col', '像素x', 'x像素'}:
                candidates['x'].append(index)
            elif compact in {'pixely', 'ypixel', 'yindex', 'row', '像素y', 'y像素'}:
                candidates['y'].append(index)
            elif cls._header_axis_kind(token) == 'z':
                candidates['z'].append(index)
                unit = cls._header_unit_hint(token)
                if unit:
                    unit_hints['z'] = unit
        mapping = {axis: values[0] for axis, values in candidates.items() if len(values) == 1}
        return {
            'mapping': mapping,
            'unit_hints': unit_hints,
            'unambiguous': len(mapping) == 3 and len(set(mapping.values())) == 3,
            'axis_candidates': candidates,
        }

    @classmethod
    def _looks_like_xyz_header(cls, tokens):
        return bool(cls._header_semantics(tokens)['unambiguous'])

    @staticmethod
    def _dedupe_header_tokens(tokens):
        result = []
        seen = {}
        for index, token in enumerate(tokens, start=1):
            base = str(token).replace('\ufeff', '').strip() or f'Col{index}'
            key = base.casefold()
            seen[key] = seen.get(key, 0) + 1
            result.append(base if seen[key] == 1 else f'{base}_{seen[key]}')
        return result

    @classmethod
    def _is_plausible_custom_header(cls, tokens, sep=None):
        cleaned = [str(token).replace('\ufeff', '').strip() for token in tokens]
        nonempty = [token for token in cleaned if token]
        if len(cleaned) < 2 or len(nonempty) < 2:
            return False
        if len({token.casefold() for token in nonempty}) < 2:
            return False
        if sum(cls._is_float_token(token) for token in nonempty) >= max(1, len(nonempty) - 1):
            return False
        joined = ' '.join(nonempty)
        assignment_marks = joined.count(':') + joined.count('=')
        if assignment_marks >= max(2, int(np.ceil(len(cleaned) * 0.3))):
            return False
        if len(joined) > max(240, len(cleaned) * 60) or any(len(token) > 100 for token in nonempty):
            return False
        sentence_words = re.findall(r'[A-Za-z\u4e00-\u9fff]+', joined)
        if len(cleaned) <= 3 and len(sentence_words) > 16:
            return False
        return True

    @classmethod
    def _header_candidate_info(cls, tokens, sep, expected_ncols=None):
        original = [str(token).replace('\ufeff', '').strip() for token in tokens]
        if expected_ncols is not None and len(original) != int(expected_ncols):
            return None
        semantics = cls._header_semantics(original)
        if semantics['unambiguous']:
            confidence = 'semantic'
        elif cls._is_plausible_custom_header(original, sep):
            confidence = 'candidate'
        else:
            return None
        return {
            'tokens': cls._dedupe_header_tokens(original),
            'sep': sep,
            'confidence': confidence,
            'mapping': semantics['mapping'] if semantics['unambiguous'] else {},
            'unit_hints': semantics['unit_hints'] if semantics['unambiguous'] else {},
        }

    @classmethod
    def _token_to_float(cls, value):
        if cls._is_missing_token(value):
            return np.nan
        try:
            return float(value)
        except (TypeError, ValueError):
            return np.nan

    @classmethod
    def _looks_like_section_title_row(cls, tokens, sep, ncols):
        """Return True for mid-body CMM section headings, repeated headers, or divider lines."""
        non_empty = [str(t).strip() for t in tokens if str(t).strip()]
        if not non_empty:
            return True
        if cls._looks_like_point_record_row(non_empty):
            return False
        # Keep physical XY positions when Z is No Data. They are records, not
        # section titles; downstream validity masks exclude them from fitting.
        if (len(tokens) >= 3 and np.isfinite(cls._token_to_float(tokens[0]))
                and np.isfinite(cls._token_to_float(tokens[1]))
                and cls._is_missing_token(tokens[2])):
            return False
        if len(non_empty) == int(ncols) and cls._header_candidate_info(non_empty, sep) is not None:
            return True
        numeric_count = sum(1 for t in non_empty if np.isfinite(cls._token_to_float(t)))
        return numeric_count < 3

    @classmethod
    def _detect_text_layout(cls, path, enc, max_scan_lines=50000, start_line_no=0,
                            layout_mode='point_table', matrix_metadata=None,
                            progress=None, cancel_event=None, forced_sep=None):
        """扫描文本开头，识别第一行有效数值数据、分隔符、列数和可选表头。
        不再命中第一组数值行就立即返回，而是比较多个候选区，避免把设备参数表误认成数据。"""
        candidates = []
        run = None
        min_data_rows = 1 if layout_mode == 'point_table' else 3
        header_candidate = None
        matrix_metadata = matrix_metadata or {}
        expected_cols = matrix_metadata.get('expected_cols')
        height_marker_line = matrix_metadata.get('height_marker_line')
        ambiguous_whitespace_matrix = False

        def finish_run(end_line_no=None):
            nonlocal run
            if run is not None and run['count'] >= min_data_rows:
                item = dict(run)
                item['data_end_line_no'] = end_line_no
                item['data_row_count'] = int(item.pop('count'))
                item.pop('last_line_no', None)
                candidates.append(item)
            run = None

        def score(item):
            count = int(item.get('data_row_count', item.get('count', 0)))
            ncols = int(item.get('ncols', 0))
            stable_matrix = layout_mode == 'height_matrix' and ncols >= 2 and count >= 2
            after_height = bool(height_marker_line is not None
                                and int(item['data_line_no']) > int(height_marker_line))
            return (int(stable_matrix), int(after_height), count * ncols, count, ncols,
                    int(item['data_line_no']))

        def best_candidate(open_run=None):
            pool = list(candidates)
            if open_run is not None and open_run.get('count', 0) >= min_data_rows:
                item = dict(open_run)
                item['data_end_line_no'] = None
                item['data_row_count'] = int(item.pop('count'))
                item.pop('last_line_no', None)
                pool.append(item)
            if not pool:
                return None
            selected = dict(max(pool, key=score))
            selected['candidate_count'] = len(pool)
            if layout_mode == 'point_table':
                matching = [
                    item for item in pool
                    if item.get('sep') == selected.get('sep')
                    and item.get('ncols') == selected.get('ncols')
                    and item.get('numeric_mask') == selected.get('numeric_mask')
                ]
                selected['section_count'] = len(matching)
                if len(matching) > 1:
                    earliest = min(matching, key=lambda item: int(item['data_line_no']))
                    if int(earliest['data_line_no']) < int(selected['data_line_no']):
                        selected['data_line_no'] = earliest['data_line_no']
                        selected['first_numeric_line'] = earliest['first_numeric_line']
                        if earliest.get('header_tokens') is not None:
                            for key in (
                                'header_tokens', 'header_line_no', 'header_sep',
                                'header_confidence', 'header_mapping', 'header_unit_hints',
                            ):
                                selected[key] = earliest.get(key)
            return selected

        with open(path, 'r', encoding=enc, errors='strict') as fh:
            records = (prefix_lines(path,enc,cancel_event,progress,'定位矩阵正文',
                                    record_limit=max_scan_lines,budget_start_line=start_line_no)
                       if layout_mode == 'height_matrix' else enumerate(fh))
            for line_no, line in records:
                cls._check_cancel(cancel_event)
                if line_no < max(0, int(start_line_no)):
                    # The lower bound excludes body candidates, but a reliable
                    # preamble/header may still supply field names and units.
                    if layout_mode != 'height_matrix':
                        preamble = line.strip().lstrip('\ufeff')
                        if preamble:
                            is_comment = preamble.startswith('#')
                            candidate_text = (preamble[1:].strip()
                                              if is_comment else preamble)
                            candidate_sep = forced_sep or cls._detect_sep_from_line(
                                candidate_text)
                            candidate_tokens = cls._split_text_line(
                                candidate_text, candidate_sep)
                            if layout_mode != 'pixel_xy':
                                candidate_tokens = cls._trim_trailing_empty_tokens(
                                    candidate_tokens)
                            candidate = cls._header_candidate_info(
                                candidate_tokens, candidate_sep)
                            if candidate and (not is_comment
                                              or candidate['confidence'] == 'semantic'):
                                candidate['line_no'] = line_no
                                header_candidate = candidate
                    continue
                if layout_mode != 'height_matrix' and line_no >= max(0, int(start_line_no)) + max_scan_lines:
                    return best_candidate(run)
                stripped = line.strip().lstrip('\ufeff')
                if not stripped:
                    if layout_mode == 'height_matrix' and run is not None:
                        run['last_line_no'] = line_no
                        continue
                    if (layout_mode == 'height_matrix' and start_line_no > 0
                            and line_no == start_line_no and expected_cols):
                        line = (forced_sep or matrix_metadata.get('body_separator') or ',').join(['']*int(expected_cols))+'\n'
                        stripped = line.strip()
                    else:
                        finish_run(line_no)
                        continue
                is_comment = stripped.startswith('#')
                candidate_text = stripped[1:].strip() if is_comment else stripped
                if is_comment and not candidate_text:
                    finish_run(line_no)
                    continue
                if is_comment:
                    candidate_sep = forced_sep or cls._detect_sep_from_line(candidate_text)
                    candidate_tokens = cls._trim_trailing_empty_tokens(
                        cls._split_text_line(candidate_text, candidate_sep))
                    candidate = cls._header_candidate_info(candidate_tokens, candidate_sep)
                    if candidate and candidate['confidence'] == 'semantic':
                        candidate['line_no'] = line_no
                        header_candidate = candidate
                    finish_run(line_no)
                    continue
                sep = forced_sep or cls._detect_sep_from_line(line.rstrip('\r\n'))
                raw_token_count = 0
                if layout_mode == 'height_matrix' and sep == r'\s+':
                    whitespace_tokens = cls._split_text_line(stripped, sep)
                    raw_token_count = len(whitespace_tokens)
                    if expected_cols is not None and len(whitespace_tokens) == int(expected_cols):
                        tokens = whitespace_tokens
                    else:
                        tokens = None
                    if tokens is None and cls._looks_like_numeric_text_row(whitespace_tokens):
                        ambiguous_whitespace_matrix = True
                        finish_run(line_no)
                        continue
                elif layout_mode == 'height_matrix':
                    tokens = cls._split_matrix_line(line, sep)
                    raw_token_count = len(tokens)
                    if expected_cols is not None:
                        if cls._looks_like_matrix_coordinate_header(tokens, expected_cols):
                            finish_run(line_no)
                            header_candidate = None
                            continue
                        tokens = cls._normalize_matrix_tokens(tokens, int(expected_cols))
                else:
                    tokens = cls._split_text_line(stripped, sep)
                    if layout_mode != 'pixel_xy':
                        tokens = cls._trim_trailing_empty_tokens(tokens)
                if tokens is None:
                    finish_run(line_no)
                    continue
                if layout_mode == 'height_matrix':
                    missing_row = all(cls._is_missing_token(t) for t in tokens)
                    if missing_row and height_marker_line is not None and line_no <= height_marker_line:
                        finish_run(line_no)
                        continue
                    is_numeric = cls._looks_like_matrix_row(
                        tokens, expected_cols,
                        allow_all_missing=(expected_cols is not None
                                           and raw_token_count >= int(expected_cols)) or
                                          (run is not None and run['ncols'] == len(tokens)))
                else:
                    is_numeric = cls._looks_like_point_record_row(tokens)
                    if layout_mode == 'pixel_xy' and not is_numeric:
                        is_numeric = cls._looks_like_pixel_record_row(tokens)
                if is_numeric:
                    same_run = (
                        run is not None and run['sep'] == sep and run['ncols'] == len(tokens)
                        and line_no == run['last_line_no'] + 1
                    )
                    if not same_run:
                        finish_run(line_no)
                        chosen_header = None
                        if (header_candidate and header_candidate['sep'] == sep
                                and len(header_candidate['tokens']) == len(tokens)):
                            chosen_header = header_candidate
                        run = {
                            'encoding': enc,
                            'sep': sep,
                            'ncols': len(tokens),
                            'data_line_no': line_no,
                            'header_tokens': (list(chosen_header['tokens'])
                                              if chosen_header else None),
                            'first_numeric_line': stripped,
                            'header_line_no': (chosen_header.get('line_no')
                                               if chosen_header else None),
                            'header_sep': (chosen_header.get('sep') if chosen_header else None),
                            'header_confidence': (chosen_header.get('confidence')
                                                  if chosen_header else 'generated'),
                            'header_mapping': (dict(chosen_header.get('mapping', {}))
                                               if chosen_header else {}),
                            'header_unit_hints': (dict(chosen_header.get('unit_hints', {}))
                                                  if chosen_header else {}),
                            'expected_cols': (int(expected_cols) if expected_cols is not None else None),
                            'expected_rows': matrix_metadata.get('expected_rows'),
                            'count': 1,
                            'has_finite_values': (layout_mode != 'height_matrix' or
                                                  any(np.isfinite(cls._token_to_float(t)) for t in tokens)),
                            'blank_origin_explicit': bool(start_line_no > 0 and line_no == start_line_no),
                            'numeric_mask': tuple(bool(np.isfinite(cls._token_to_float(t))) for t in tokens),
                            'last_line_no': line_no,
                        }
                    else:
                        run['count'] += 1
                        run['last_line_no'] = line_no
                        if layout_mode == 'height_matrix':
                            run['has_finite_values'] |= any(np.isfinite(cls._token_to_float(t)) for t in tokens)
                    if (layout_mode == 'height_matrix' and not run['has_finite_values']
                            and not start_line_no and matrix_metadata.get('expected_rows')
                            and run['count'] > int(matrix_metadata['expected_rows'])):
                        raise PrefixSearchLimitError('高度标记之后的全空逻辑记录超过声明矩阵行数，无法确定正文起点；请手动指定准确正文搜索起始行，不会自动压缩这些记录。')
                    header_candidate = None
                    # 宽矩阵读取单行成本很高；确认稳定后即可停止布局扫描。
                    if (run['has_finite_values'] and
                            ((layout_mode == 'height_matrix' and run['ncols'] >= 8 and run['count'] >= 32)
                             or run['count'] >= 512)):
                        return best_candidate(run)
                    if progress is not None and line_no and line_no % 1000 == 0:
                        progress(20, f"正在识别矩阵数据区: {line_no:,} 行")
                    continue
                finish_run(line_no)
                candidate = cls._header_candidate_info(tokens, sep)
                if candidate:
                    candidate['line_no'] = line_no
                    header_candidate = candidate
                elif not (layout_mode == 'point_table'
                          and header_candidate is not None
                          and header_candidate.get('confidence') == 'semantic'):
                    header_candidate = None
        finish_run(run['last_line_no'] + 1 if run is not None else None)
        selected = best_candidate()
        if selected is None and layout_mode == 'height_matrix' and ambiguous_whitespace_matrix:
            raise ValueError(
                "无法唯一确定 Z Matrix 列宽，请手动指定矩阵列数或使用具有固定分隔符的文件。")
        return selected

    @classmethod
    def _packed_excel_candidate(cls, raw, start_row=0, forced_delimiter=None):
        """Find a semicolon-like logical table stored inside one physical Excel column."""
        best = None
        delimiters = ((forced_delimiter,) if forced_delimiter is not None
                      else (';', '；', '\t', '|', ','))
        for physical_col in raw.columns:
            values = raw[physical_col].tolist()
            for delimiter in delimiters:
                run = None
                candidates = []
                for row_index in range(max(0, int(start_row)), len(values)):
                    value = values[row_index]
                    text = '' if pd.isna(value) else str(value).strip()
                    tokens = cls._trim_trailing_empty_tokens(cls._split_text_line(text, delimiter))
                    valid = cls._looks_like_point_record_row(tokens)
                    if valid:
                        if run is not None and run['ncols'] == len(tokens) and row_index == run['end'] + 1:
                            run['rows'].append(tokens)
                            run['end'] = row_index
                        else:
                            if run is not None and len(run['rows']) >= 3:
                                candidates.append(run)
                            run = {'physical_col': physical_col, 'delimiter': delimiter,
                                   'start': row_index, 'end': row_index,
                                   'ncols': len(tokens), 'rows': [tokens]}
                    else:
                        if run is not None and len(run['rows']) >= 3:
                            candidates.append(run)
                        run = None
                if run is not None and len(run['rows']) >= 3:
                    candidates.append(run)
                for candidate in candidates:
                    score = len(candidate['rows']) * candidate['ncols']
                    if best is None or score > best['score']:
                        best = dict(candidate, score=score)
        return best

    def _read_packed_single_column_excel(self, path, raw):
        delimiter = self._delimiter_override()
        if delimiter == r'\s+':
            delimiter = '\t'
        candidate = self._packed_excel_candidate(
            raw, start_row=self._configured_start_line(self.input_layout_mode),
            forced_delimiter=delimiter)
        if candidate is None:
            raise ValueError(
                "XYZ点表模式下，Excel只有一个物理列，但未找到连续的分隔式XYZ数据区。\n"
                "支持英文/中文分号、Tab、竖线或逗号；每条记录至少需包含3个数值字段。")
        physical_col = candidate['physical_col']
        delimiter = candidate['delimiter']
        start = int(candidate['start'])
        header_info = None
        header_row = None
        for row_index in range(start):
            value = raw.at[row_index, physical_col]
            text = '' if pd.isna(value) else str(value).strip()
            if not text:
                continue
            is_comment = text.startswith('#')
            candidate_text = text[1:].strip() if is_comment else text
            possible = self._trim_trailing_empty_tokens(
                self._split_text_line(candidate_text, delimiter))
            possible_info = self._header_candidate_info(
                possible, delimiter, expected_ncols=candidate['ncols'])
            if is_comment and possible_info and possible_info['confidence'] != 'semantic':
                continue
            if possible_info:
                header_info = possible_info
                header_row = row_index
            elif not is_comment:
                header_info = None
                header_row = None
        header_tokens = (list(header_info['tokens']) if header_info else
                         [f'Col{i+1}' for i in range(candidate['ncols'])])

        logical_rows = []
        for row_index in range(start, len(raw)):
            value = raw.at[row_index, physical_col]
            text = '' if pd.isna(value) else str(value).strip()
            if not text or text.startswith('#'):
                continue
            tokens = self._trim_trailing_empty_tokens(self._split_text_line(text, delimiter))
            if len(tokens) == candidate['ncols']:
                logical_rows.append(tokens)
        frame = pd.DataFrame(logical_rows or candidate['rows'], columns=header_tokens)
        metadata = {}
        metadata_end = header_row if header_row is not None else start
        for row_index in range(max(0, metadata_end)):
            value = raw.at[row_index, physical_col]
            text = '' if pd.isna(value) else str(value).strip()
            if not text:
                continue
            parts = self._trim_trailing_empty_tokens(self._split_text_line(text, delimiter))
            if len(parts) >= 2 and str(parts[0]).strip():
                metadata[str(parts[0]).strip()] = delimiter.join(str(part).strip() for part in parts[1:])
        delimiter_label = {';': ';', '；': '；', '\t': 'Tab', '|': '|', ',': ','}[delimiter]
        self.import_info.update({
            'strategy': 'Excel单列分隔式XYZ读取',
            'source_format': 'Excel单列分隔XYZ点表',
            'sampled': False,
            'sample_method_key': 'full',
            'extrema_preserved': True,
            'import_rows': len(frame),
            'packed_single_column': True,
            'packed_delimiter': delimiter_label,
            'packed_physical_column': int(physical_col) + 1 if isinstance(physical_col, (int, np.integer)) else str(physical_col),
            'header_source_line': (header_row + 1) if header_row is not None else None,
            'header_confidence': header_info['confidence'] if header_info else 'generated',
            'header_source': 'excel_single_column',
            'header_auto_mapping': dict(header_info.get('mapping', {})) if header_info else {},
            'header_unit_hints': dict(header_info.get('unit_hints', {})) if header_info else {},
            'metadata': metadata,
            'notes': f"单列拆分 {delimiter_label} | 跳过前置说明 {start} 行",
        })
        self.last_import_note = (
            f"已将Excel物理列拆分为 {candidate['ncols']} 个逻辑字段；"
            f"数据从第 {start + 1} 行开始，保留 {len(metadata)} 项前置扫描参数。")
        return frame

    @classmethod
    def _extract_text_preamble_metadata(cls, path, enc, data_line_no, header_line_no=None,
                                        cancel_event=None):
        metadata = {}
        try:
            with open(path, 'r', encoding=enc, errors='ignore') as handle:
                for row_index, line in enumerate(handle):
                    if row_index % 32 == 0:
                        cls._check_cancel(cancel_event)
                    if row_index >= int(data_line_no):
                        break
                    if header_line_no is not None and row_index == int(header_line_no):
                        continue
                    text = line.strip().lstrip('\ufeff')
                    if not text or text.startswith('#'):
                        continue
                    delimiter = cls._detect_sep_from_line(text)
                    parts = cls._trim_trailing_empty_tokens(cls._split_text_line(text, delimiter))
                    if len(parts) >= 2 and str(parts[0]).strip():
                        metadata[str(parts[0]).strip()] = (
                            delimiter.join(str(part).strip() for part in parts[1:]))
        except Exception:
            return {}
        return metadata

    def _excel_height_matrix_metadata(self, raw):
        metadata = {
            'expected_rows': None, 'expected_cols': None,
            'pitch_x_um': float(self.height_matrix_pitch_x_um),
            'pitch_y_um': float(self.height_matrix_pitch_y_um),
            'z_unit': str(self.height_matrix_z_unit),
            'source_format': 'Excel Z矩阵', 'detected_fields': [], 'metadata': {},
        }
        keyence = False
        for _, row in raw.head(5000).iterrows():
            values = ['' if pd.isna(value) else str(value).strip() for value in row.tolist()]
            text = ' '.join(value for value in values if value)
            if not text:
                continue
            normalized = unicodedata.normalize('NFKC', text).replace('μ', 'µ')
            lowered = normalized.lower()
            if 'imagedatacsv' in lowered or 'keyence' in lowered or '基恩士' in lowered:
                keyence = True
            numbers = re.findall(r'[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?', normalized)
            value = float(numbers[-1]) if numbers else None
            if value is not None and '水平' in normalized:
                metadata['expected_cols'] = int(round(value)); metadata['detected_fields'].append('水平')
            if value is not None and '垂直' in normalized:
                metadata['expected_rows'] = int(round(value)); metadata['detected_fields'].append('垂直')
            if value is not None and re.search(r'xy\s*校准', lowered):
                factor = 0.001 if 'nm' in lowered else (1000.0 if 'mm' in lowered else 1.0)
                metadata['pitch_x_um'] = value * factor
                metadata['pitch_y_um'] = value * factor
                metadata['detected_fields'].append('XY校准')
            if value is not None and any(word in lowered for word in ('pitch','pixel size','pixel spacing','采样间距','像素尺寸')):
                factor = 0.001 if 'nm' in lowered else (1000.0 if 'mm' in lowered else 1.0)
                for axis in ('x','y'):
                    if re.search(r'(^|[^a-z])'+axis+r'([^a-z]|$)', lowered):
                        metadata[f'pitch_{axis}_um'] = value*factor
                        metadata['detected_fields'].append('Pitch '+axis.upper())
            if ('单位' in normalized or 'unit' in lowered) and ('高度' in normalized or 'z' in lowered):
                if re.search(r'(^|\W)mm(\W|$)', lowered): metadata['z_unit'] = 'mm'
                elif re.search(r'(^|\W)(um|µm)(\W|$)', lowered): metadata['z_unit'] = 'µm'
                metadata['detected_fields'].append('Z单位')
        if keyence:
            metadata['source_format'] = 'Keyence VR ImageDataCsv'
        metadata['detected_fields'] = list(dict.fromkeys(metadata['detected_fields']))
        return metadata

    def _read_excel_height_matrix(self, path, raw, progress=None, cancel_event=None):
        """Read an explicitly selected Excel Z matrix, allowing metadata rows above it."""
        manual_start = self._configured_start_line('height_matrix')
        metadata = self._excel_height_matrix_metadata(raw)
        if matrix_source.enabled(self):
            for i in range(manual_start,len(raw)):
                row = raw.iloc[i].tolist()
                self._check_cancel(cancel_event)
                header = matrix_source.axis_header(self,row,getattr(self,'matrix_axes',False))
                if header:
                    xs,units = header
                    data = np.empty((len(raw)-i-1,len(xs)),float)
                    ys = []
                    for j,values in enumerate(raw.iloc[i+1:].itertuples(index=False,name=None)):
                        self._check_cancel(cancel_event)
                        ys.append(self._token_to_float(values[0]))
                        data[j] = [self._token_to_float(v) for v in values[1:]]
                    return matrix_source.ordinary(self,path,self._mask_matrix_missing_values(data,metadata.get('invalid_values')),
                        metadata,ReadContext(progress,cancel_event),(xs,ys,units),start=i+1)
                if not getattr(self,'matrix_axes',False) and self._looks_like_matrix_row(row,None):
                    break
            if getattr(self,'matrix_axes',False):
                raise ValueError('Excel 未找到等间距 X 坐标轴')
        manual_cols = int(getattr(self, 'height_matrix_cols', 0) or 0)
        manual_rows = int(getattr(self, 'height_matrix_rows', 0) or 0)
        declared_rows = metadata.get('expected_rows')
        if manual_cols > 0:
            metadata['expected_cols'] = manual_cols
        expected_cols = metadata.get('expected_cols')
        runs = []
        run = None
        for row_index in range(manual_start, len(raw)):
            self._check_cancel(cancel_event)
            row = raw.iloc[row_index].tolist()
            if expected_cols is not None:
                row = row[:int(expected_cols)]
                if len(row) < int(expected_cols):
                    row.extend([np.nan] * (int(expected_cols) - len(row)))
            valid = self._looks_like_matrix_row(row, expected_cols)
            if valid:
                if run is not None and run['ncols'] == len(row) and row_index == run['end'] + 1:
                    run['rows'].append(row)
                    run['end'] = row_index
                else:
                    if run is not None and len(run['rows']) >= 3:
                        runs.append(run)
                    run = {'start': row_index, 'end': row_index, 'ncols': len(row), 'rows': [row]}
            else:
                if run is not None and len(run['rows']) >= 3:
                    runs.append(run)
                run = None
        if run is not None and len(run['rows']) >= 3:
            runs.append(run)
        if not runs:
            raise ValueError("Z矩阵模式下，Excel中未找到至少3行、2列的连续数值矩阵区。")
        selected = max(runs, key=lambda item: len(item['rows']) * item['ncols'])
        values = np.asarray(
            [[self._token_to_float(value) for value in row] for row in selected['rows']], dtype=float)
        coordinate_header = False
        if values.shape[1] >= 3 and np.isnan(values[0, 0]) and np.isfinite(values[1:,0]).any() and self._regular_numeric_sequence(values[0, 1:]):
            values = values[1:, 1:]
            coordinate_header = True
        elif values.shape[1] >= 3 and values.shape[0] >= 3:
            first_column = values[:, 0]
            if (self._regular_numeric_sequence(first_column)
                    and np.allclose(first_column, np.round(first_column), rtol=0.0, atol=1e-9)
                    and abs(abs(float(np.median(np.diff(first_column)))) - 1.0) <= 1e-9):
                values = values[:, 1:]
                coordinate_header = True
        if values.shape[0] < 2 or values.shape[1] < 2:
            raise ValueError("Excel矩阵去除坐标标签后小于2×2，无法生成面型。")
        if manual_rows > 0 and values.shape[0] != manual_rows:
            raise ValueError(
                f"Excel Z Matrix 行数与用户设定冲突："
                f"用户指定 {manual_rows}，实际 {values.shape[0]}。")
        if expected_cols is not None and values.shape[1] != int(expected_cols):
            raise ValueError(
                f"Excel Z Matrix 列数与表头冲突：声明 {int(expected_cols)}，实际 {values.shape[1]}。")
        if matrix_source.enabled(self):
            return matrix_source.ordinary(self,path,self._mask_matrix_missing_values(values,metadata.get('invalid_values')),
                metadata,ReadContext(progress,cancel_event),start=selected['start'],coordinate_header=coordinate_header)
        pitch_x, pitch_y, pitch_source = self._resolve_matrix_pitch(metadata)
        z_override = str(getattr(self, 'import_z_unit', 'auto'))
        z_unit = z_override if z_override != 'auto' else str(metadata['z_unit'])
        valid_points = int(np.isfinite(values).sum())
        point_threshold = int(getattr(self, 'matrix_analysis_threshold', 400_000))
        import_limit = self._large_text_import_limit()
        sampled = bool(getattr(self, 'auto_sample_large_text', True)
                       and (valid_points > point_threshold or
                            valid_points > import_limit))
        if progress is not None:
            progress(55, f"Excel矩阵有效点 {valid_points:,}，正在准备分析数据")
        if sampled:
            frame, method_key, extrema_preserved = self._sample_height_matrix_array(
                values, pitch_x, pitch_y, method=self.large_file_sample_method)
            strategy = 'Excel高度矩阵分析前采样'
        else:
            frame = self._height_matrix_dataframe(
                values, values.shape[0], values.shape[1], pitch_x, pitch_y)
            method_key, extrema_preserved, strategy = 'full', True, 'Excel高度矩阵全量读取'
        actual_rows = int(values.shape[0])
        row_count_mismatch = bool(
            declared_rows is not None and actual_rows != int(declared_rows))
        row_warning = (
            f"表头声明 {int(declared_rows)} 行，实际正文 {actual_rows} 行，"
            "已按实际矩阵正文导入。"
            if row_count_mismatch else "")
        self.import_info.update({
            'strategy': strategy,
            'source_format': metadata['source_format'],
            'sampled': sampled,
            'sample_method_key': method_key,
            'extrema_preserved': extrema_preserved,
            'height_matrix': True,
            'matrix_rows': actual_rows,
            'matrix_cols': int(values.shape[1]),
            'declared_rows': (int(declared_rows) if declared_rows is not None else None),
            'actual_rows': actual_rows,
            'manual_expected_rows': (manual_rows if manual_rows > 0 else None),
            'row_count_mismatch': row_count_mismatch,
            'source_matrix_positions': int(values.size),
            'source_record_rows': actual_rows,
            'source_valid_rows': valid_points,
            'original_valid_points': valid_points,
            'analysis_points': len(frame),
            'display_points': min(len(frame), self._display_limit()),
            'matrix_data_start_row': int(selected['start']) + 1,
            'matrix_coordinate_header': coordinate_header,
            'matrix_pitch_x_um': pitch_x,
            'matrix_pitch_y_um': pitch_y,
            'sampling_pitch_x_um': pitch_x,
            'sampling_pitch_y_um': pitch_y,
            'sampling_pitch_source': pitch_source,
            'matrix_z_unit': z_unit,
            'z_source_field': '矩阵高度值',
            'z_source_unit': z_unit,
            'import_rows': len(frame),
            'valid_rows': len(frame),
            'matrix_metadata': metadata,
            'matrix_analysis_threshold': point_threshold,
            'topology_method': ('sampled_matrix8'
                                if self.import_info.get('sample_method_key') == 'stride'
                                else ('matrix8' if self.import_info.get('sample_method_key') == 'full'
                                      else 'Delaunay/adaptive kNN')),
            'notes': (f"Excel矩阵 {actual_rows}×{values.shape[1]} | 有效 {valid_points:,} | "
                      f"分析 {len(frame):,} | 跳过前置说明 {selected['start']} 行"
                      + (f" | 警告: {row_warning}" if row_warning else "")),
        })
        self.last_import_note = (
            f"已按Z矩阵读取Excel：{actual_rows}×{values.shape[1]}；有效 {valid_points:,}，"
            f"分析 {len(frame):,}；跳过前置说明 {selected['start']} 行。"
            + (f" {row_warning}" if row_warning else ""))
        if progress is not None:
            progress(85, "Excel Z Matrix 解析完成，正在初始化分析数据")
        return frame

    @staticmethod
    def _read_text_header(path, max_lines=50000, cancel_event=None):
        """Return a usable text encoding and the requested leading lines."""
        last_error = None
        for enc in ('utf-8-sig', 'gbk', 'utf-16', 'latin-1'):
            try:
                lines = []
                with open(path, 'r', encoding=enc, errors='strict') as handle:
                    for _ in range(max_lines):
                        if cancel_event is not None and cancel_event.is_set():
                            raise TaskCancelled()
                        line = handle.readline(IMPORT_GUARD_POLICY.prefix_max_line_chars+1)
                        if not line:
                            break
                        if len(line) > IMPORT_GUARD_POLICY.prefix_max_line_chars:
                            raise PrefixSearchLimitError('文件签名检查遇到过长单行，请检查文件布局或分隔符。')
                        lines.append(line.rstrip('\r\n'))
                return enc, lines
            except (UnicodeError, OSError) as exc:
                last_error = exc
        raise ValueError(f"无法识别文本编码: {last_error}")

    @classmethod
    def _text_format_signature(cls, path, cancel_event=None):
        """Detect only deterministic device signatures; never infer from numeric width."""
        try:
            cls._check_cancel(cancel_event)
            enc, lines = cls._read_text_header(path, max_lines=12, cancel_event=cancel_event)
            cls._check_cancel(cancel_event)
        except (TaskCancelled,PrefixSearchLimitError):
            raise
        except Exception:
            return None, None
        first = lines[0].strip().lstrip('\ufeff') if lines else ''
        if first == 'Zygo XYZ Data File - Format 1':
            return 'zygo_xyz_format_1', enc
        if 'Precitec Optronik' in first and 'FSS Explorer' in first:
            return 'precitec_fss', enc
        return None, enc

    def _read_extension_table(self, entry, path, progress=None, cancel_event=None):
        result = FormatRegistry().read(entry, path, ReadContext(progress, cancel_event))
        return self._instrument_result_table(result, entry, path, progress, cancel_event)

    def _read_builtin_instrument(self, path, kind, progress=None, cancel_event=None):
        from ..readers import plux, fizeau_asc, datx
        reader = {'sensofar_plux': plux, 'fizeau_asc': fizeau_asc, 'fizeau_datx': datx}[kind]
        context = ReadContext(progress, cancel_event)
        if matrix_source.enabled(self):
            auto_plux = reader is plux and self.matrix_mode == 'auto'
            limit = max(3, self._large_text_import_limit()) if auto_plux else None
            result = matrix_source.instrument(self, path, kind, reader, context, auto_limit=limit)
            if not isinstance(result, dict):
                return result
            self.import_info['matrix_mode'] = 'auto'
        elif reader is plux:
            limit = max(3, self._large_text_import_limit()) if getattr(self, 'auto_sample_large_text', True) else 0
            result = reader.read(path, context, point_limit=limit)
        else:
            result = reader.read(path, context)
        entry = dict(name={'sensofar_plux':'Sensofar PLUX', 'fizeau_asc':'菲索 ASC', 'fizeau_datx':'菲索 DATX'}[kind], id=kind, version='builtin')
        return self._instrument_result_table(result, entry, path, progress, cancel_event)

    def _instrument_result_table(self, result, entry, path, progress=None, cancel_event=None):
        self._check_cancel(cancel_event)
        info = self.import_info
        info.update({
            'source_format': entry['name'], 'format_extension_id': entry['id'] if entry['version'] != 'builtin' else '',
            'builtin_instrument': entry['id'] if entry['version'] == 'builtin' else '',
            'format_extension_version': entry['version'], 'format_extension_api': 1,
            'format_extension_layer': result.get('layer_id', ''),
            'metadata': result.get('metadata', {}), 'notes': result.get('notes', ''),
            'strategy': '内置仪器格式读取' if entry['version'] == 'builtin' else '格式扩展读取', 'parser_engine': entry['id'],
            'header_auto_mapping': {'x': 0, 'y': 1, 'z': 2},
            'header_unit_hints': {'x': 'mm', 'y': 'mm', 'z': 'mm'},
            'count_mapping': ['X', 'Y', 'Z'],
        })
        if result['kind'] == 'height_matrix':
            z = np.asarray(result['z'], dtype=float)
            retained = result.get('_plux_points') if entry['id']=='sensofar_plux' and entry['version']=='builtin' else None
            if retained is not None:
                rows, cols, valid, stride, indices = retained
                r,c = np.divmod(indices, cols)
                heights = z
            else:
                rows, cols = z.shape
                valid = int(np.isfinite(z).sum())
                stride = 1
                limit = max(3, self._large_text_import_limit())
                if getattr(self, 'auto_sample_large_text', True) and valid > limit:
                    stride = max(1, int(np.ceil(np.sqrt(z.size / limit))))
                    while ((rows + stride - 1) // stride) * ((cols + stride - 1) // stride) > limit:
                        stride += 1
                r, c = np.meshgrid(np.arange(0, rows, stride), np.arange(0, cols, stride), indexing='ij')
                heights = z[r, c]
                keep = np.isfinite(heights)
                if not np.any(keep):
                    raise ValueError('规则采样未命中有效高度，请关闭自动抽样或提高上限后重试')
                r, c, heights = r[keep], c[keep], heights[keep]
            origin = result.get('origin_xy_mm', [0., 0.])
            frame = pd.DataFrame({
                'X': origin[0] + c * result['pitch_x_mm'],
                'Y': origin[1] + r * result['pitch_y_mm'], 'Z': heights,
                '_matrix_row': r, '_matrix_col': c,
                '_topology_row': r // stride, '_topology_col': c // stride,
            })
            info.update({
                'height_matrix': True, 'input_layout_mode': 'height_matrix',
                'matrix_z_unit': 'mm', 'matrix_rows': rows, 'matrix_cols': cols,
                'source_matrix_positions': int(rows*cols), 'source_record_rows': rows,
                'source_valid_rows': valid, 'original_valid_points': valid,
                'missing_points': int(rows*cols - valid),
                'sampled': stride > 1, 'extrema_preserved': stride == 1,
                'sample_method_key': 'stride' if stride > 1 else 'full',
                'analysis_stride_n': stride,
                'topology_method': 'sampled_matrix8' if stride > 1 else 'matrix8',
                'sampling_pitch_x_um': result['pitch_x_mm'] * 1000,
                'sampling_pitch_y_um': result['pitch_y_mm'] * 1000,
                'sampling_pitch_source': '格式扩展文件元数据',
            })
        else:
            frame = pd.DataFrame({k.upper(): np.asarray(result[k], dtype=float)
                                  for k in ('x', 'y', 'z')})
            frame = frame[np.isfinite(frame[['X', 'Y', 'Z']]).all(axis=1)].reset_index(drop=True)
            info.update({'source_record_rows': len(result['z']),
                         'source_valid_rows': len(frame), 'input_layout_mode': 'point_table'})
        self._check_cancel(cancel_event)
        if result['kind'] == 'height_matrix':
            from ..optical_overlay import OpticalOverlay, grid_extent
            grid = dict(shape=[rows, cols], pitch=[result['pitch_x_mm'],result['pitch_y_mm']], origin=list(origin))
            info['source_grid'] = grid
            image = result.get('optical_image')
            if image is not None:
                frame.attrs['optical_overlay'] = OpticalOverlay(image=image,
                    base_extent=tuple(result.get('optical_extent') or grid_extent(grid['shape'],grid['pitch'],grid['origin'])),
                    source_paths=(str(path),),source_kind={'sensofar_plux':'plux_embedded','fizeau_asc':'asc_embedded','fizeau_datx':'datx_embedded'}.get(entry['id'],'external_single'),
                    mapping_status='文件标定（首次使用请核对方向）',notes=result.get('optical_image_source',''))
        self.last_import_note = info['notes']
        return self._enforce_analysis_input_cap(frame, reader=entry['name'])

    def _read_table(self, path, progress=None, cancel_event=None):
        """鲁棒读取表格文件：
        - 文本类(.csv/.txt/.tsv/.dat/.asc/.xyz): 自动尝试 utf-8-sig/gbk/utf-16/latin-1；自动识别分隔符；
          自动跳过#注释行、空行、坏行；识别无表头/普通表头/Zeiss类复杂头。
        - 超过设定阈值的文本文件可在 pandas 全量读入前预抽样，默认使用文件位置均匀采样。
          也可切换到空间网格采样，每格保留代表点、Z最小点和Z最大点。
        - Excel类(.xlsx/.xls/.xlsm): pd.read_excel，不做预抽样。
        """
        self.last_import_note = ""
        self._reset_import_info(path)
        self._check_cancel(cancel_event)
        if progress is not None:
            progress(5, "正在识别文件类型和编码")
        suffix = Path(path).suffix.lower()
        selected = getattr(self, 'input_layout_mode', 'point_table')
        if suffix == '.datx':
            return self._read_builtin_instrument(path, 'fizeau_datx', progress, cancel_event)
        if suffix == '.plux':
            return self._read_builtin_instrument(path, 'sensofar_plux', progress, cancel_event)
        is_fizeau = False
        if suffix in ('.asc', '.dat', '.txt'):
            with open(path, 'rb') as probe:
                is_fizeau = probe.readline(512).decode('utf-8-sig',errors='replace').strip() == 'Zygo ASCII Data File - Format 2'
        if is_fizeau:
            return self._read_builtin_instrument(path, 'fizeau_asc', progress, cancel_event)
        if selected in ('sensofar_plux', 'fizeau_asc', 'fizeau_datx'):
            return self._read_builtin_instrument(path, selected, progress, cancel_event)
        # Extensions cannot override built-in text/Excel semantics.
        if suffix and suffix not in self.TEXT_SUFFIXES + self.EXCEL_SUFFIXES:
            entry = FormatRegistry().reader_for(suffix)
            if entry:
                return self._read_extension_table(entry, path, progress, cancel_event)
            if suffix == '.plux':
                raise ValueError('请安装并启用 Sensofar PLUX 格式扩展（主程序 V4.7.7 或更高）。')
        file_size = Path(path).stat().st_size
        layout_mode = getattr(self, 'input_layout_mode', 'point_table')
        if layout_mode not in ('point_table', 'pixel_xy', 'height_matrix', 'zygo_xyz'):
            layout_mode = 'point_table'
        self.import_info['input_layout_mode'] = layout_mode

        signature = None
        signature_encoding = None
        if suffix in self.TEXT_SUFFIXES or suffix == '':
            signature, signature_encoding = self._text_format_signature(path, cancel_event)
        if layout_mode == 'zygo_xyz':
            if suffix not in self.TEXT_SUFFIXES and suffix != '':
                raise ValueError("Zygo XYZ 导入仅支持文本类文件。")
            if signature != 'zygo_xyz_format_1':
                raise ValueError(
                    "当前选择了 Zygo XYZ，但文件首行不是 'Zygo XYZ Data File - Format 1'。\n"
                    "请核对文件，或在导入策略中切换为 XYZ 点表。")
            df = self._read_zygo_xyz(
                path, signature_encoding, file_size, progress=progress,
                cancel_event=cancel_event)
            self.import_info['display_limit'] = self._display_limit()
            self._update_import_status_label()
            return self._enforce_analysis_input_cap(df, reader='Zygo XYZ')
        if signature == 'zygo_xyz_format_1' and layout_mode == 'pixel_xy':
            df = self._read_zygo_xyz(
                path, signature_encoding, file_size, progress=progress,
                cancel_event=cancel_event)
            self.import_info['input_layout_mode'] = 'pixel_xy'
            self.import_info['display_limit'] = self._display_limit()
            return self._enforce_analysis_input_cap(df, reader='Zygo XYZ')
        if signature == 'zygo_xyz_format_1':
            raise ValueError(
                "检测到 Zygo XYZ Data File - Format 1。\n"
                "为避免错误坐标，请在“导入策略”中选择“Pixel XY / 像素XY”或兼容的“Zygo XYZ”。")
        if signature == 'precitec_fss' and layout_mode != 'point_table':
            raise ValueError(
                "检测到 Precitec FSS Explorer 点表。请在“导入策略”中选择“XYZ 点表”后重新导入。")
        if signature == 'precitec_fss':
            df = self._read_precitec_fss(
                path, signature_encoding, file_size, progress=progress,
                cancel_event=cancel_event)
            self.import_info['display_limit'] = self._display_limit()
            self._update_import_status_label()
            return self._enforce_analysis_input_cap(df, reader='Precitec FSS')

        if (suffix in self.TEXT_SUFFIXES or suffix == '') and signature is None:
            if progress is not None:
                progress(8, "正在检查格式")
            preflight = validate_selected_layout(path, layout_mode, cancel_event,
                        start_line_no=self._configured_start_line(layout_mode))
            self.import_info['preflight'] = dict(preflight)
            self.import_info['preflight_status'] = preflight.get('status','passed')

        if suffix in self.EXCEL_SUFFIXES:
            self._check_cancel(cancel_event)
            if progress is not None:
                progress(12, "正在读取 Excel 工作表")
            raw_excel = self._read_excel_raw_cancelable(
                path, suffix, progress=progress, cancel_event=cancel_event)
            nonempty_excel = raw_excel.dropna(axis=1, how='all')
            if layout_mode == 'height_matrix':
                df = self._read_excel_height_matrix(
                    path, raw_excel, progress=progress, cancel_event=cancel_event)
                self.import_info['display_limit'] = self._display_limit()
                if progress is None:
                    self._update_import_status_label()
                return self._enforce_analysis_input_cap(df, reader='Excel Z Matrix')
            if nonempty_excel.shape[1] == 1:
                df = self._read_packed_single_column_excel(path, raw_excel)
            else:
                df = self._read_multi_column_excel(path, raw_excel)
        elif suffix in self.TEXT_SUFFIXES or suffix == '':
            last_err = None
            attempt_errors = []
            df = None
            layout = None

            for enc in self._encoding_candidates():
                try:
                    self._check_cancel(cancel_event)
                    search_start = self._configured_start_line(layout_mode)
                    matrix_metadata = None
                    if layout_mode == 'height_matrix':
                        manual_cols = int(getattr(self, 'height_matrix_cols', 0) or 0)
                        manual_rows = int(getattr(self, 'height_matrix_rows', 0) or 0)
                        matrix_metadata = self._scan_height_matrix_metadata(
                            path, enc, progress=progress, cancel_event=cancel_event)
                        if manual_cols > 0:
                            matrix_metadata['expected_cols'] = manual_cols
                            matrix_metadata['detected_fields'].append('手动列数')
                        if manual_rows > 0:
                            matrix_metadata['detected_fields'].append('手动行数')
                    layout = self._detect_text_layout(
                        path, enc, start_line_no=search_start, layout_mode=layout_mode,
                        matrix_metadata=matrix_metadata, progress=progress,
                        cancel_event=cancel_event, forced_sep=self._delimiter_override())
                    if layout is not None:
                        if matrix_metadata is not None:
                            layout['matrix_metadata'] = matrix_metadata
                        break
                    attempt_errors.append(f"{enc}: layout failed: no stable {layout_mode} body")
                except (TaskCancelled,PrefixSearchLimitError):
                    raise
                except Exception as e:
                    last_err = e
                    detail = ' '.join(str(e).split())[:240] or type(e).__name__
                    attempt_errors.append(f"{enc}: {type(e).__name__}: {detail}")
                    layout = None
                    if (layout_mode == 'height_matrix' and isinstance(e, ValueError)
                            and '超出列包含非空数据' in str(e)):
                        raise

            if layout is not None:
                enc = layout['encoding']
                sep = layout['sep']
                ncols = layout['ncols']
                col_names = layout['header_tokens'] if layout['header_tokens'] else [f'Col{i+1}' for i in range(ncols)]
                if layout_mode == 'height_matrix':
                    if not self._looks_like_height_matrix_layout(path, enc, layout, cancel_event, progress):
                        raise ValueError(
                            "当前导入策略选择了Z矩阵，但文件中未找到稳定的二维数值矩阵区。\n"
                            "请检查正文搜索起始行，或在文件导入策略中切换为XYZ点表。")
                    df = self._read_height_matrix_table(
                        path, enc, layout, file_size, progress, cancel_event)
                    self.import_info['display_limit'] = self._display_limit()
                    if progress is None:
                        self._update_import_status_label()
                    return self._enforce_analysis_input_cap(df, reader='Text Z Matrix')
                text_metadata = self._extract_text_preamble_metadata(
                    path, enc, layout['data_line_no'], layout.get('header_line_no'),
                    cancel_event)
                auto_sample = bool(getattr(self, 'auto_sample_large_text', True))
                if auto_sample and file_size >= self._large_text_threshold_bytes():
                    if layout_mode == 'pixel_xy':
                        df = self._sample_large_pixel_text(
                            path, enc, sep, ncols, col_names,
                            layout['data_line_no'], progress, cancel_event)
                    else:
                        df = self._sample_large_text(
                            path, enc, sep, ncols, col_names,
                            layout['data_line_no'], progress, cancel_event)
                else:
                    df = self._read_full_delimited_text(
                        path, enc, sep, ncols, col_names, layout['data_line_no'],
                        progress=progress, cancel_event=cancel_event)
                    df = self._enforce_full_text_row_limit(
                        df, path, enc, sep, ncols, col_names,
                        layout['data_line_no'], layout_mode,
                        progress, cancel_event)
                    if not self.import_info.get('sampled'):
                        self.import_info.update({
                            'strategy': '文本全量读取',
                            'source_format': ('通用文本Pixel XY点表'
                                              if layout_mode == 'pixel_xy'
                                              else '通用文本XYZ点表'),
                            'sampled': False,
                            'sample_method_key': 'full',
                            'extrema_preserved': True,
                            'import_rows': len(df),
                            'notes': f"编码 {enc}"
                        })
                    else:
                        self.import_info.setdefault(
                            'source_format',
                            '通用文本Pixel XY点表' if layout_mode == 'pixel_xy'
                            else '通用文本XYZ点表')
                self.import_info['metadata'] = text_metadata
                self.import_info['preamble_rows_skipped'] = int(layout['data_line_no'])
                self.import_info['header_source_line'] = (
                    int(layout['header_line_no']) + 1 if layout.get('header_line_no') is not None else None)
                self.import_info['header_confidence'] = layout.get('header_confidence', 'generated')
                self.import_info['header_source'] = 'text'
                self.import_info['header_auto_mapping'] = dict(layout.get('header_mapping', {}))
                self.import_info['header_unit_hints'] = dict(layout.get('header_unit_hints', {}))
                if text_metadata:
                    self.import_info['notes'] += f" | 前置参数 {len(text_metadata)} 项"
                skipped_sections = int(self.import_info.get('section_header_rows_skipped', 0) or 0)
                if skipped_sections > 0:
                    self.import_info['notes'] += f" | 跳过分段标题 {skipped_sections} 行"
            else:
                if layout_mode == 'height_matrix':
                    if isinstance(last_err, ValueError) and "无法唯一确定 Z Matrix 列宽" in str(last_err):
                        raise last_err
                    search_row = int(getattr(self, 'import_search_start_row', 0) or 0)
                    requested_cols = int(getattr(self, 'height_matrix_cols', 0) or 0)
                    diagnostic = '\n'.join(f"- {item}" for item in attempt_errors)
                    raise ValueError(
                        "Z Matrix 正文识别失败。\n"
                        f"正文搜索起始行: {search_row or '自动'}\n"
                        f"分隔符: {self.import_delimiter}\n"
                        f"用户预期列数: {requested_cols or '自动/metadata'}\n"
                        f"编码尝试:\n{diagnostic or '- 未产生诊断'}")
                # 回退到 pandas 嗅探；不建议用于超大未知格式文件，因此超过阈值时给出明确提示。
                auto_sample = bool(getattr(self, 'auto_sample_large_text', True))
                if auto_sample and file_size >= self._large_text_threshold_bytes():
                    raise ValueError("文件超过超大文本阈值，但前5000行未识别到有效数值数据行；\n"
                                     "为避免全量读入卡死，已停止导入。请检查Zeiss TXT头部格式，或关闭自动抽样后重试。")
                fallback_seps = ((self._delimiter_override(),)
                                 if self._delimiter_override() is not None
                                 else (None, ',', '\t', ';', '；', '|', r'\s+'))
                for enc in self._encoding_candidates():
                    for sep in fallback_seps:
                        try:
                            df_try = pd.read_csv(path, sep=sep, engine='python', encoding=enc,
                                                 comment='#', skip_blank_lines=True, on_bad_lines='skip',
                                                 na_values=list(self.MISSING_TEXT_TOKENS),
                                                 keep_default_na=True)
                            if df_try.shape[1] >= 2:
                                df = df_try
                                self.import_info.update({
                                    'strategy': '文本全量读取(回退嗅探)',
                                    'source_format': ('通用文本Pixel XY点表'
                                                      if layout_mode == 'pixel_xy'
                                                      else '通用文本XYZ点表'),
                                    'sampled': False,
                                    'sample_method_key': 'full',
                                    'extrema_preserved': True,
                                    'import_rows': len(df),
                                    'notes': f"编码 {enc}"
                                })
                                break
                        except Exception as e:
                            last_err = e
                    if df is not None:
                        break
                if df is None:
                    raise ValueError(f"文本解析失败（已尝试 utf-8/gbk/utf-16/latin-1 编码与常见分隔符）: {last_err}")
        else:
            raise ValueError(f"不支持的文件格式: {suffix}\n"
                             f"支持: {', '.join(self.TEXT_SUFFIXES + self.EXCEL_SUFFIXES)}")

        # 清理列名: 去 BOM、去首尾空白
        df.columns = self._dedupe_header_tokens(
            [str(c).replace('\ufeff', '').strip() for c in df.columns])

        # 如果列名仍像数字，说明第一行可能是数据；统一改为 Col1..ColN
        def _is_num(s):
            try:
                float(str(s)); return True
            except (TypeError, ValueError):
                return False
        if df.shape[1] >= 2 and all(_is_num(c) for c in df.columns):
            df.columns = [f'Col{i+1}' for i in range(df.shape[1])]

        if df.empty or df.shape[1] < 2:
            raise ValueError("文件内容为空或有效列少于 2 列，请检查文件。")

        self.import_info['import_rows'] = len(df)
        if not self.import_info.get('sampled'):
            self.import_info['source_total_rows'] = len(df)
            self.import_info['source_total_rows_estimated'] = False
        self.import_info['display_limit'] = self._display_limit()
        self.import_info.setdefault(
            'input_semantics',
            {'point_table': 'xyz_physical', 'pixel_xy': 'pixel_xy',
             'height_matrix': 'height_matrix', 'zygo_xyz': 'pixel_xy'}.get(
                 layout_mode, 'xyz_physical'))
        self._check_cancel(cancel_event)
        if progress is not None:
            progress(88, "文件解析完成，正在标准化坐标与列映射")
        self._update_import_status_label()
        return self._enforce_analysis_input_cap(
            df, reader=('Excel point table' if suffix in self.EXCEL_SUFFIXES
                        else f'Text {layout_mode}'))

    @history_input_boundary
    def load_memory_result(self, x, y, z_mm, *, name, quality=None, metadata=None):
        from copy import deepcopy
        arrays = [np.asarray(v, dtype=float).copy() for v in (x, y, z_mm)]
        if any(v.ndim != 1 for v in arrays) or len({len(v) for v in arrays}) != 1:
            raise ValueError('内存结果坐标长度不一致')
        valid = np.logical_and.reduce([np.isfinite(v) for v in arrays])
        if valid.sum() < 1:
            raise ValueError('内存结果有效点不足')
        self._capture_workspace_file()
        # Install the new point set atomically. Display/filter signals otherwise
        # repaint it with the previous file's ROI indices during setCurrentIndex.
        self.xy_raster.reset()
        with ExitStack() as signals:
            controls = (self.cb_filter, self.cb_surface_display, self.canvas.xy_mode,
                        self.cb_x_col, self.cb_y_col, self.cb_z_col,
                        self.cb_x_unit, self.cb_y_unit, self.cb_z_unit)
            for control in controls:
                signals.enter_context(QSignalBlocker(control))
            self.df_raw = pd.DataFrame(dict(zip(('X','Y','Z'), (v[valid] for v in arrays))))
            self.absolute_raw_df = None  # Not a replayable source file.
            self._point_selection_ready = False
            self.active_idx = None
            self.current_coeffs = self.last_metrics = None
            self.high_order_models = {}
            self._high_order_inputs = None
            self._analysis_z_full = None
            self.derived_columns = []; self.worksheet_data = None; self.pending_recipe = None
            self._df_version += 1
            self.current_source_name = str(name)
            q = deepcopy(quality or {})
            q.setdefault('estimated', False)
            q.setdefault('sampled', False)
            q.setdefault('label', '抽样估计' if q['estimated'] else '全量计算')
            q.setdefault('warning', '输入包含估计值，请核对结果质量。' if q['estimated'] else '')
            self.optical_overlay = None
            self.optical_options = self._default_optical_options()
            self._sync_optical_controls()
            self.import_info = {'source_path': '', 'source_sha256': '', 'strategy': '内存结果编辑副本',
                'source_format': (metadata or {}).get('result_type', 'VIG image'), 'input_layout_mode': 'point_table',
                'import_rows': len(self.df_raw), 'valid_rows': len(self.df_raw),
                'source_valid_rows': len(self.df_raw), 'source_total_rows': len(self.df_raw),
                'sampled': bool(q.get('estimated')), 'extrema_preserved': q.get('extrema_preserved', True),
                'memory_result': True, 'memory_quality': q, 'memory_provenance': deepcopy(metadata or {})}
            self.transform_pipeline = []; self.manual_delete_operations = []
            self._manual_delete_mask_history = []; self.pending_delete_operation = None
            self.manual_mask = np.ones(len(self.df_raw), dtype=bool)
            self.temp_selected_mask = np.zeros(len(self.df_raw), dtype=bool)
            self._sigma_async_result = None; self._spatial_async_result = None
            self.cb_filter.setCurrentIndex(0)
            self.cb_surface_display.setCurrentIndex(0)
            self.canvas.xy_mode.setCurrentIndex(self.canvas.xy_mode.findData('points'))
            self.display_surface_mode = 'raw'; self.display_detrended = False
            self.clear_rois(update=False)
            self._invalidate_smart_roi_runtime_cache(topology=True, masks=True, reason='载入内存结果编辑副本')
            for cb, name_ in ((self.cb_x_col,'X'),(self.cb_y_col,'Y'),(self.cb_z_col,'Z')):
                cb.clear(); cb.addItems(['X','Y','Z']); cb.setCurrentText(name_)
            for cb in (self.cb_x_unit,self.cb_y_unit,self.cb_z_unit):cb.setCurrentText('mm')
            self.lbl_source.setText('当前数据: ' + str(name))
        self.update_analysis()
        self.tabs.setCurrentIndex(0)
        self._workspace_active = None
        self._refresh_file_workspace()
        return True

    def load_file(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "载入数据", dialog_initial_path('import'),
            FormatRegistry().file_filter())
        if not path:
            return False
        remember_dialog_path('import', path)
        return self.open_workspace_file(path)

    @history_input_boundary
    def load_path(self, path, _parsed_payload=None, *, _file_recipe=None, _file_reader=None, _file_result=None, _completion=None, _preverified_path=None, _history_stamp=None):
        """Load a known path; used by both the file dialog and platform integration."""
        if self._sanitize_recent_path(str(path)) is None:
            self._show_status('文件路径无效', 6000)
            if callable(_completion):
                _completion(False)
            return False
        if _preverified_path is not None:
            path = str(_preverified_path)
        else:
            try:
                path = str(Path(path).expanduser().resolve())
            except (RuntimeError, OSError, ValueError) as exc:
                self._show_status(f"文件路径无效：{exc}", 6000)
                if callable(_completion):
                    _completion(False)
                return False
        if (_parsed_payload is None
                and (self.isVisible() or _completion is not None) and self._task_thread is None):
            previous_info = copy.deepcopy(getattr(self, 'import_info', {}))
            previous_note = str(getattr(self, 'last_import_note', ''))
            state_names = (
                'optical_overlay', 'optical_options', 'absolute_raw_df', 'derived_columns', 'worksheet_data', 'df_raw', 'manual_mask', 'temp_selected_mask',
                'manual_delete_operations', '_manual_delete_mask_history',
                'pending_delete_operation', 'active_idx', 'transform_pipeline',
                'current_coeffs', 'current_source_name', 'n_filtered', 'last_metrics',
                '_point_selection_ready',
                'last_sigma_summary', 'last_spatial_filter_summary',
                '_analysis_z_full', '_spatial_async_result',
                'high_order_models', '_high_order_inputs',
                'roi_enabled', 'roi_shapes', 'last_roi_keep_count',
                'display_surface_mode', 'display_detrended',
                '_trans_cache_key', '_trans_cache_data',
                'parallel_base', 'parallel_measure', 'parallel_result',
                '_parallel_revision', 'data_stack', 'data_base1', 'data_base2')
            missing_state = object()
            previous_state = {name: getattr(self, name, missing_state) for name in state_names}
            view_state = None
            if hasattr(self, 'canvas'):
                view_state = {
                    'XY': (self.canvas.ax_xy.get_xlim(), self.canvas.ax_xy.get_ylim()),
                    'XZ': (self.canvas.ax_xz.get_xlim(), self.canvas.ax_xz.get_ylim()),
                    'YZ': (self.canvas.ax_yz.get_xlim(), self.canvas.ax_yz.get_ylim()),
                    '3D': (self.canvas.ax3d.get_xlim3d(), self.canvas.ax3d.get_ylim3d(),
                           self.canvas.ax3d.get_zlim3d(), self.canvas.ax3d.elev,
                           self.canvas.ax3d.azim),
                }
            adjustment_state = None
            if hasattr(self, 'adjustment_panel'):
                adjustment_state = (self.adjustment_panel.result,
                                    copy.deepcopy(self.adjustment_panel.context))
            combo_state = {}
            for name in ('cb_x_col', 'cb_y_col', 'cb_z_col',
                         'cb_x_unit', 'cb_y_unit', 'cb_z_unit'):
                combo = getattr(self, name, None)
                if combo is not None:
                    combo_state[name] = ([combo.itemText(i) for i in range(combo.count())],
                                         combo.currentText())
            label_state = {name: getattr(self, name).text() for name in
                           ('lbl_source', 'lbl_eqn', 'lbl_z', 'lbl_pv', 'lbl_ttv',
                            'lbl_rx', 'lbl_ry', 'lbl_rms', 'lbl_p97', 'lbl_std3', 'lbl_filter_info')
                           if hasattr(self, name)}
            previous_recipe = self.pending_recipe
            previous_xy_mode = self.canvas.xy_mode.currentIndex()
            reader = _file_recipe or _file_reader
            previous_import_settings = self._current_recipe_dict() if reader is not None else None
            if reader is not None:
                self._apply_recipe_import_settings(reader, persist=False)
                self.pending_recipe = _file_recipe
            from ..import_progress import ImportProgressDialog
            dialog = ImportProgressDialog(Path(path).name, self)
            self._import_dialog = dialog
            self._file_workspace_import_error = ''
            self._import_mapping_ready = False
            dialog.cancelRequested.connect(self._cancel_background_task)
            dialog.open()

            def restore_previous():
                old_df = previous_state['df_raw']
                dataset_was_replaced = old_df is not missing_state and self.df_raw is not old_df
                self.import_info = previous_info
                self.last_import_note = previous_note
                self.pending_recipe = previous_recipe
                if previous_import_settings is not None:
                    self._apply_recipe_import_settings(previous_import_settings, persist=False)
                for name, value in previous_state.items():
                    if value is missing_state:
                        if hasattr(self, name):
                            delattr(self, name)
                    else:
                        setattr(self, name, value)
                self._sync_optical_controls()
                if self.df_raw is not None:
                    self._render_optical_overlay()
                for name, (items, current) in combo_state.items():
                    combo = getattr(self, name)
                    combo.blockSignals(True)
                    combo.clear(); combo.addItems(items); combo.setCurrentText(current)
                    combo.blockSignals(False)
                for name, value in label_state.items():
                    getattr(self, name).setText(value)
                if hasattr(self, '_update_parallel_result_ui'):
                    self._update_parallel_result_ui()
                if adjustment_state is not None:
                    self.adjustment_panel.result, self.adjustment_panel.context = adjustment_state
                    if self.adjustment_panel.result is not None:
                        self.adjustment_panel.render()
                self.canvas.xy_mode.setCurrentIndex(previous_xy_mode)
                self._update_import_status_label()
                if (dataset_was_replaced and getattr(self, 'df_raw', None) is not None and
                        getattr(self, 'active_idx', None) is not None):
                    self.update_plots_only(preserve_view=True)
                    if view_state is not None:
                        self._restore_plot_view_state(view_state)
                        self.canvas.draw()

            def task(progress, cancel_event):
                from ..file_workspace import fingerprint
                before = fingerprint(Path(path))
                frame = self._read_table(path, progress, cancel_event)
                if isinstance(frame,NativeMatrixSource):
                    if self.pending_recipe:
                        raise ValueError('原生全量矩阵暂不支持 Recipe 重放，请选择抽样计算')
                    if before != fingerprint(Path(path)):
                        raise ValueError('读取期间文件已改变，请重新导入')
                    frame.fingerprint = before
                return {
                    'frame': frame,
                    'import_info': copy.deepcopy(self.import_info),
                    'last_import_note': str(self.last_import_note),
                }

            def success(payload):
                dialog.begin_commit()
                self._import_ui_stage(88, '正在应用列映射与单位')
                ok = self.load_path(path, _parsed_payload=payload, _preverified_path=path,
                                    _history_stamp=_history_stamp, _file_recipe=_file_recipe,
                                    _file_reader=_file_reader, _file_result=_file_result)
                completed = bool(ok and self._import_mapping_ready)
                awaiting_mapping = bool(ok and self.import_info.get('mapping_required'))
                if (completed or awaiting_mapping) and not isinstance(payload['frame'],NativeMatrixSource):
                    from ..matrix_panel import detach
                    detach(self)
                    self._update_import_status_label()
                if awaiting_mapping:
                    if _completion is not None:
                        _completion(True)
                    # Reading succeeded. Keep the parsed data available to the
                    # mapping panel rather than rolling back the new dataset.
                    dialog.finish_mapping_required()
                    self._import_dialog = None
                    dialog.deleteLater()
                    self._update_import_status_label()
                    return
                if completed:
                    self._on_task_progress(100, "文件导入、标准化与首次分析完成")
                detail = self._file_workspace_import_error or '读取已结束，分析尚未完成。请检查列映射、有效点数与导入提示。'
                dialog.finish(completed, detail)
                self._import_dialog = None
                if completed:
                    self.statusBar().clearMessage()
                    self._update_import_status_label()
                    dialog.deleteLater()
                else:
                    restore_previous()
                    if _file_recipe is not None and previous_import_settings is not None and self.df_raw is not None:
                        self.apply_recipe(previous_import_settings, remap_current_data=False,
                                          show_message=False, file_workspace=True)
                        self.pending_recipe = previous_recipe
                if _completion is not None:
                    _completion(completed)

            def failure(message):
                restore_previous()
                if _completion is not None:
                    _completion(False)
                dialog.finish(False, f'导入失败：{message}')
                self._import_dialog = None

            def cancelled():
                self._workspace_append_queue = []
                restore_previous()
                if _completion is not None:
                    _completion(False)
                dialog.finish(False, '已取消导入，保留此前有效数据。')
                self._import_dialog = None
                self._show_status("文件导入已取消，已保留此前有效数据。", 5000)

            started = self._run_background_task(
                "文件导入", task, success, failure, on_cancel=cancelled)
            if started:
                self.task_progress.hide()
                self.btn_cancel_task.hide()
            return started
        try:
            from ..matrix_panel import attach,detach
            if _parsed_payload is None:
                frame = self._read_table(path)
                if isinstance(frame,NativeMatrixSource):
                    from ..file_workspace import fingerprint
                    frame.fingerprint = fingerprint(Path(path))
                    attach(self,frame,path)
                    return True
                self.absolute_raw_df = frame
            else:
                if isinstance(_parsed_payload['frame'],NativeMatrixSource):
                    self.import_info = _parsed_payload['import_info']
                    attach(self,_parsed_payload['frame'],path,_file_reader)
                    if not getattr(self,'_workspace_skip_recent',False):
                        self._remember_recent_file(path)
                    return True
                self.absolute_raw_df = _parsed_payload['frame']
                self.import_info = copy.deepcopy(_parsed_payload['import_info'])
                self.last_import_note = str(_parsed_payload['last_import_note'])

            # Invalidate pending display jobs before a new file can clear axes
            # or wait for manual column mapping. Never repaint the previous file.
            self.xy_raster.reset()
            self.optical_overlay = self.absolute_raw_df.attrs.pop('optical_overlay', None)
            self.optical_options = self._default_optical_options()
            self._sync_optical_controls()

            if _file_result is not None:
                provenance = _file_result['metadata']
                self.import_info.update(memory_result=True, memory_quality=_file_result['quality'],
                                        memory_provenance=provenance,
                                        source_format=provenance.get('result_type', '计算结果'))
            if self.pending_recipe is None:
                self.canvas.xy_mode.setCurrentIndex(self.canvas.xy_mode.findData('points'))
            self.current_source_name = Path(path).name
            self.derived_columns = []
            self.worksheet_data = None
            if self.pending_recipe is not None:
                self._materialize_derived_columns(self.pending_recipe.get('derived_columns', []), self.pending_recipe.get('worksheet'))
            self.lbl_source.setText(f"当前数据: {self.current_source_name}")

            if _file_reader is not None and _file_recipe is None:
                fallback_units = _file_reader.get('units', {})
                for axis in 'xyz':
                    self._safe_set_combo_text(getattr(self, f'cb_{axis}_unit'), fallback_units.get(f'{axis}_unit'))
            cols = [str(c) for c in self.absolute_raw_df.columns]
            for combo, default in ((self.cb_x_unit, 'mm'), (self.cb_y_unit, 'mm'),
                                   (self.cb_z_unit, 'µm')):
                if combo.currentIndex() < 0:
                    combo.setCurrentText(default)
            for cb in [self.cb_x_col, self.cb_y_col, self.cb_z_col]:
                cb.blockSignals(True); cb.clear(); cb.addItems(cols); cb.blockSignals(False)
                for index, col in enumerate(cols):
                    preview = ', '.join(str(value) for value in self.absolute_raw_df.iloc[:5, index])
                    cb.setItemData(index, f'{col}\n前5行: {preview}', Qt.ItemDataRole.ToolTipRole)

            mapping_required = False
            manual_indices = tuple(int(getattr(self, name, 0) or 0) - 1
                                   for name in ('import_x_col', 'import_y_col', 'import_z_col'))
            manual_mapping = all(index >= 0 for index in manual_indices)
            if self.import_info.get('format_extension_id') or self.import_info.get('builtin_instrument'):
                self.cb_x_col.setCurrentText('X')
                self.cb_y_col.setCurrentText('Y')
                self.cb_z_col.setCurrentText('Z')
                for combo in (self.cb_x_unit, self.cb_y_unit, self.cb_z_unit):
                    combo.setCurrentText('mm')
            elif manual_mapping:
                if len(set(manual_indices)) != 3 or max(manual_indices) >= len(cols):
                    raise ValueError("手动 X/Y/Z 列号必须互不重复且位于文件列范围内。")
                self.cb_x_col.setCurrentIndex(manual_indices[0])
                self.cb_y_col.setCurrentIndex(manual_indices[1])
                self.cb_z_col.setCurrentIndex(manual_indices[2])
            elif (self.import_info.get('height_matrix') or
                    self.import_info.get('source_format') == 'Zygo XYZ Data File - Format 1') \
                    and all(c in cols for c in ('X', 'Y', 'Z')):
                self.cb_x_col.setCurrentText('X')
                self.cb_y_col.setCurrentText('Y')
                self.cb_z_col.setCurrentText('Z')
                self.cb_x_unit.setCurrentText('mm')
                self.cb_y_unit.setCurrentText('mm')
                if self.import_info.get('source_format') == 'Zygo XYZ Data File - Format 1':
                    self.cb_z_unit.setCurrentText('µm')
                else:
                    self.cb_z_unit.setCurrentText(self.import_info.get('matrix_z_unit', self.height_matrix_z_unit))
            elif self.import_info.get('source_format') == 'Precitec FSS Explorer SCAN PATH DATA':
                self.cb_x_col.setCurrentText(self.import_info['mapping_x_col'])
                self.cb_y_col.setCurrentText(self.import_info['mapping_y_col'])
                self.cb_z_col.setCurrentText(self.import_info['mapping_z_col'])
                self.cb_x_unit.setCurrentText('mm')
                self.cb_y_unit.setCurrentText('mm')
                self.cb_z_unit.setCurrentText('µm')
            elif (len(cols) == 3 and
                  all(re.fullmatch(r'Col\d+', c) for c in cols)):
                # Column count does not establish coordinate semantics or units.
                mapping_required = True
            else:
                semantic = (self._pixel_header_semantics(cols)
                            if self.input_layout_mode == 'pixel_xy'
                            else self._header_semantics(cols))
                if semantic['unambiguous']:
                    mapping = semantic['mapping']
                    self.cb_x_col.setCurrentIndex(mapping['x'])
                    self.cb_y_col.setCurrentIndex(mapping['y'])
                    self.cb_z_col.setCurrentIndex(mapping['z'])
                    units = semantic.get('unit_hints', {})
                    if units.get('x'): self.cb_x_unit.setCurrentText(units['x'])
                    if units.get('y'): self.cb_y_unit.setCurrentText(units['y'])
                    if units.get('z'): self.cb_z_unit.setCurrentText(units['z'])
                else:
                    # 自定义或无表头多列只保留列名，禁止静默猜前三列。
                    self.cb_x_col.setCurrentIndex(0)
                    self.cb_y_col.setCurrentIndex(0)
                    self.cb_z_col.setCurrentIndex(0)
                    mapping_required = True

            override_units = {
                'x': str(getattr(self, 'import_x_unit', 'auto')),
                'y': str(getattr(self, 'import_y_unit', 'auto')),
                'z': str(getattr(self, 'import_z_unit', 'auto')),
            }
            for axis, combo in (('x', self.cb_x_unit), ('y', self.cb_y_unit),
                                ('z', self.cb_z_unit)):
                if self.import_info.get('native_full'):
                    combo.setCurrentText(self.import_info['header_unit_hints'][axis])
                elif override_units[axis] != 'auto':
                    combo.setCurrentText(override_units[axis])
            self.import_info['auto_mapping_result'] = {
                'x': self.cb_x_col.currentText(),
                'y': self.cb_y_col.currentText(),
                'z': self.cb_z_col.currentText(),
            }
            if mapping_required and self.pending_recipe is None:
                self.import_info['mapping_required'] = True
                for combo in (self.cb_x_col, self.cb_y_col, self.cb_z_col):
                    combo.setPlaceholderText('请选择列')
                    combo.setCurrentIndex(-1)
                for axis, combo in (('x', self.cb_x_unit), ('y', self.cb_y_unit),
                                    ('z', self.cb_z_unit)):
                    combo.setPlaceholderText('请选择单位')
                    if override_units[axis] == 'auto':
                        combo.setCurrentIndex(-1)
                self.df_raw = None
                self.manual_mask = None
                self.active_idx = None
                self.last_metrics = None
                self.current_coeffs = None
                self.high_order_models = {}
                self._invalidate_smart_roi_runtime_cache(
                    topology=True, masks=True, reason='等候手动列映射')
                self._clear_result_labels()
                for axes in (self.canvas.ax_xy, self.canvas.ax_xz,
                             self.canvas.ax_yz, self.canvas.ax3d):
                    axes.clear()
                self.canvas.draw()
                self.cb_x_col.setFocus()
                self._update_import_status_label()
                self._show_status(
                    "文件已读取：请选择 X/Y/Z 列及各轴单位，再点击“应用映射”。", 15000)
                self._workflow_notice("information", "需要列映射",
                    "文件已读取，但无法唯一确定 X/Y/Z 列。\n"
                    "请在左侧“列映射与单位”中选择 X/Y/Z 对应列及各轴单位，\n"
                    "再点击“应用映射并解析数据”。已读取的数据会保留，无需重新导入。")
            elif self.pending_recipe is not None:
                units = self.pending_recipe.get('units', {}) or {}
                self._safe_set_combo_text(self.cb_x_unit, units.get('x_unit'))
                self._safe_set_combo_text(self.cb_y_unit, units.get('y_unit'))
                self._safe_set_combo_text(self.cb_z_unit, units.get('z_unit'))
                mapping = self.pending_recipe.get('column_mapping', {}) or {}
                if _file_recipe is not None and any(mapping.get(f'{axis}_col') not in cols for axis in 'xyz'):
                    raise ValueError('工作组保存的列映射在源文件中不可用。')

                self._safe_set_combo_text(self.cb_x_col, mapping.get('x_col'))
                self._safe_set_combo_text(self.cb_y_col, mapping.get('y_col'))
                self._safe_set_combo_text(self.cb_z_col, mapping.get('z_col'))
                if self.apply_mapping(preserve_analysis_settings=True) is False:
                    raise ValueError("列映射或数据标准化失败。")
                self.apply_recipe(
                    self.pending_recipe, path_hint='已随当前文件自动应用', remap_current_data=False,
                    show_message=_file_recipe is None and not getattr(self, '_automation_mode', False),
                    file_workspace=_file_recipe is not None)
                if _file_recipe is not None and self._last_deletion_replay['status'] not in ('ok', 'empty'):
                    raise ValueError(self._last_deletion_replay.get('message') or '工作组删点状态无法恢复。')
            else:
                if self.apply_mapping() is False:
                    raise ValueError("列映射或数据标准化失败。")
            self._update_import_status_label()
            if _parsed_payload is None:
                detach(self)
            if not getattr(self, '_workspace_skip_recent', False):
                self._remember_recent_file(path)
            if self.last_import_note and not self.import_info.get('mapping_required'):
                self._show_status(self.last_import_note.replace('\n', ' | '), 15000)
                self.btn_bigfile_settings.setToolTip(
                    "设置XYZ点表/Z矩阵/Zygo XYZ布局、超大文本预抽样、采样间距和显示上限。\n\n"
                    f"最近导入说明：\n{self.last_import_note}")

            # 寄存器保留提示（多层流程需要跨文件保留，故不自动清空）
            if any(s is not None for s in (self.data_stack, self.data_base1, self.data_base2)):
                self._show_status(
                    "提示: 多层寄存器仍保留之前的数据，如属不同物料请到[多层]页点击[清空全部寄存器]。", 10000)
            return True
        except Exception as e:
            if _file_recipe is not None and getattr(self, '_import_dialog', None) is not None:
                self._file_workspace_import_error = str(e)
            else:
                self._workflow_notice("critical", "导入失败", str(e))
            return False

    def _import_ui_stage(self, value, message):
        if getattr(self, '_import_dialog', None) is not None:
            self._on_task_progress(value, message)
            from PyQt6.QtCore import QEventLoop
            QApplication.processEvents(QEventLoop.ProcessEventsFlag.ExcludeUserInputEvents)

    def apply_mapping(self, preserve_analysis_settings=False):
        if getattr(self,'matrix_panel',None) is not None and self.absolute_raw_df is None:
            from ..matrix_panel import NOTICE
            self._show_status(NOTICE,8000)
            return None
        if self.absolute_raw_df is None:
            self._show_status("当前无原始文件可映射（计算／内存结果不支持重新映射）", 5000)
            return
        try:
            derived_z = self.cb_z_col.currentText() in {d['name'] for d in getattr(self, 'derived_columns', [])}
            if self.import_info.get('format_extension_id') or self.import_info.get('builtin_instrument'):
                # Reader API already returns physical mm. Stale CSV/Pixel
                # overrides and Recipes must not rescale it a second time.
                columns = [(self.cb_x_col, 'X'), (self.cb_y_col, 'Y')]
                if not derived_z:
                    columns.append((self.cb_z_col, 'Z'))
                for combo, name in columns:
                    combo.setCurrentText(name)
                units = [self.cb_x_unit, self.cb_y_unit]
                if not derived_z:
                    units.append(self.cb_z_unit)
                for combo in units:
                    combo.setCurrentText('mm')
            xc, yc, zc = self.cb_x_col.currentText(), self.cb_y_col.currentText(), self.cb_z_col.currentText()
            if len({xc, yc, zc}) != 3:
                raise ValueError('X/Y/Z 必须选择三个不同的数据列。')
            if any(combo.currentText() not in ('mm', 'µm', 'nm') for combo in
                   (self.cb_x_unit, self.cb_y_unit, self.cb_z_unit)):
                raise ValueError('请选择 X、Y、Z 各轴的单位后再应用映射。')
            for name, col in (("X", xc), ("Y", yc), ("Z", zc)):
                if col not in self.absolute_raw_df.columns:
                    raise ValueError(f"{name}列 '{col}' 不在文件列中，请重新选择列映射。")
            if 'count_mapping' not in self.import_info:
                inferred = self._infer_xyz_column_indices(
                    list(self.absolute_raw_df.columns), len(self.absolute_raw_df.columns))
                inferred_names = ([self.absolute_raw_df.columns[i] for i in inferred]
                                  if inferred is not None else [xc, yc, zc])
                self.import_info['count_mapping'] = [
                    self.import_info.get('mapping_x_col', inferred_names[0]),
                    self.import_info.get('mapping_y_col', inferred_names[1]),
                    self.import_info.get('mapping_z_col', inferred_names[2])]
            generic_pixel = (
                getattr(self, 'input_layout_mode', 'point_table') == 'pixel_xy'
                and not self.import_info.get('format_extension_id') and not self.import_info.get('builtin_instrument')
                and self.import_info.get('source_format') != 'Zygo XYZ Data File - Format 1')
            temp_df = pd.DataFrame()
            temp_df['X'] = pd.to_numeric(self.absolute_raw_df[xc], errors='coerce')
            temp_df['Y'] = pd.to_numeric(self.absolute_raw_df[yc], errors='coerce')
            temp_df['Z'] = pd.to_numeric(self.absolute_raw_df[zc], errors='coerce')
            z_down_col = None
            for col_name in self.absolute_raw_df.columns:
                cleaned = re.sub(r'\([^)]*\)|\[[^\]]*\]', '', str(col_name))
                if re.sub(r'[\s_\-]+', '', cleaned).lower() == 'zdown':
                    z_down_col = col_name
                    break
            if z_down_col is not None:
                temp_df['_z_down'] = pd.to_numeric(self.absolute_raw_df[z_down_col], errors='coerce')
            if '_matrix_row' in self.absolute_raw_df.columns and '_matrix_col' in self.absolute_raw_df.columns:
                temp_df['_matrix_row'] = pd.to_numeric(self.absolute_raw_df['_matrix_row'], errors='coerce')
                temp_df['_matrix_col'] = pd.to_numeric(self.absolute_raw_df['_matrix_col'], errors='coerce')
            if '_topology_row' in self.absolute_raw_df.columns and '_topology_col' in self.absolute_raw_df.columns:
                temp_df['_topology_row'] = pd.to_numeric(self.absolute_raw_df['_topology_row'], errors='coerce')
                temp_df['_topology_col'] = pd.to_numeric(self.absolute_raw_df['_topology_col'], errors='coerce')
            if generic_pixel:
                raw_x = temp_df['X'].to_numpy(dtype=float)
                raw_y = temp_df['Y'].to_numpy(dtype=float)
                raw_z = temp_df['Z'].to_numpy(dtype=float)
                valid_xy = (np.isfinite(raw_x) & np.isfinite(raw_y) &
                            (np.abs(raw_x - np.rint(raw_x)) <= 1e-6) &
                            (np.abs(raw_y - np.rint(raw_y)) <= 1e-6))
                missing_count = int(np.sum(valid_xy & ~np.isfinite(raw_z)))
                if np.any(valid_xy):
                    px = np.rint(raw_x[valid_xy]).astype(np.int64)
                    py = np.rint(raw_y[valid_xy]).astype(np.int64)
                    matrix_cols = int(px.max() - px.min() + 1)
                    matrix_rows = int(py.max() - py.min() + 1)
                    self.import_info.update({
                        'missing_points': missing_count,
                        'matrix_cols': matrix_cols,
                        'matrix_rows': matrix_rows,
                        'source_matrix_positions': matrix_cols * matrix_rows,
                    })
            temp_df = temp_df.dropna(subset=['X', 'Y', 'Z'])
            self._import_ui_stage(91, '正在校验有效坐标并转换物理单位')

            if len(temp_df) < 1:
                raise ValueError("没有有效数据点，请检查列映射与单位选择。")
            self.import_info['valid_rows'] = int(len(temp_df))
            self.import_info['original_valid_points'] = int(
                self.import_info.get('original_valid_points') or len(temp_df))
            self.import_info['analysis_points'] = int(len(temp_df))
            self.import_info['analysis_rows'] = int(len(temp_df))

            unit_m = {"mm": 1.0, "µm": 1e-3, "nm": 1e-6}
            if self.import_info.get('source_format') == 'Zygo XYZ Data File - Format 1':
                # Zygo专用解析器已经生成mm坐标，且标准正文Z固定为µm。
                self.cb_x_unit.setCurrentText('mm')
                self.cb_y_unit.setCurrentText('mm')
                if not derived_z:
                    self.cb_z_unit.setCurrentText('µm')
            x_unit = self.cb_x_unit.currentText()
            y_unit = self.cb_y_unit.currentText()
            z_unit = self.cb_z_unit.currentText()
            if generic_pixel:
                pixel_x = temp_df['X'].to_numpy(dtype=float)
                pixel_y = temp_df['Y'].to_numpy(dtype=float)
                rounded_x = np.rint(pixel_x)
                rounded_y = np.rint(pixel_y)
                if (np.max(np.abs(pixel_x - rounded_x)) > 1e-6 or
                        np.max(np.abs(pixel_y - rounded_y)) > 1e-6):
                    raise ValueError("Pixel X/Y 必须为整数像素序号；请检查导入类型或列映射。")
                matrix_col = rounded_x.astype(np.int64)
                matrix_row = rounded_y.astype(np.int64)
                temp_df['_matrix_col'] = matrix_col
                temp_df['_matrix_row'] = matrix_row
                temp_df['X'] = ((pixel_x - float(getattr(self, 'pixel_origin_x', 0.0))) *
                                float(self.height_matrix_pitch_x_um) / 1000.0)
                temp_df['Y'] = ((pixel_y - float(getattr(self, 'pixel_origin_y', 0.0))) *
                                float(self.height_matrix_pitch_y_um) / 1000.0)
                if not self.import_info.get('sampled', False):
                    temp_df['_topology_row'] = matrix_row
                    temp_df['_topology_col'] = matrix_col
                if not self.import_info.get('sampled', False) and np.any(valid_xy):
                    dx = float(self.height_matrix_pitch_x_um) / 1000.
                    dy = float(self.height_matrix_pitch_y_um) / 1000.
                    self.import_info['source_grid'] = dict(
                        shape=[matrix_rows, matrix_cols], pitch=[dx, dy],
                        origin=[(float(px.min())-float(getattr(self,'pixel_origin_x',0.)))*dx,
                                (float(py.min())-float(getattr(self,'pixel_origin_y',0.)))*dy])
                self.import_info.update({
                    'input_semantics': 'pixel_xy',
                    'sampling_pitch_x_um': float(self.height_matrix_pitch_x_um),
                    'sampling_pitch_y_um': float(self.height_matrix_pitch_y_um),
                    'sampling_pitch_source': ('用户手动' if self.pitch_source == 'manual'
                                              else 'Auto/用户默认'),
                    'pixel_origin_x': float(getattr(self, 'pixel_origin_x', 0.0)),
                    'pixel_origin_y': float(getattr(self, 'pixel_origin_y', 0.0)),
                    'topology_method': ('sampled_matrix8'
                                        if '_topology_row' in temp_df.columns and
                                           self.import_info.get('sampled')
                                        else ('matrix8' if '_topology_row' in temp_df.columns
                                              else 'Delaunay/adaptive kNN')),
                })
            else:
                temp_df['X'] = temp_df['X'] * unit_m[x_unit]
                temp_df['Y'] = temp_df['Y'] * unit_m[y_unit]
            temp_df['Z'] = temp_df['Z'] * unit_m[z_unit]
            if '_z_down' in temp_df.columns:
                z_down_header = str(z_down_col or '').lower()
                z_down_unit_inferred = False
                if re.search(r'(?:[\(\[\s_/]|^)(nm)(?:[\)\]\s]|$)', z_down_header):
                    z_down_unit = 'nm'
                elif re.search(r'(?:[\(\[\s_/]|^)(mm)(?:[\)\]\s]|$)', z_down_header):
                    z_down_unit = 'mm'
                elif re.search(r'(?:[\(\[\s_/]|^)(um|µm|μm)(?:[\)\]\s]|$)', z_down_header):
                    z_down_unit = 'µm'
                else:
                    z_down_unit = z_unit
                    z_down_unit_inferred = True
                temp_df['_z_down'] = temp_df['_z_down'] * unit_m[z_down_unit]
                self.import_info['z_down_source_field'] = str(z_down_col)
                self.import_info['z_down_source_unit'] = z_down_unit
                self.import_info['z_down_unit'] = z_down_unit
                self.import_info['z_down_unit_inferred'] = bool(z_down_unit_inferred)
            self.import_info['mapped_finite_points'] = int(
                np.isfinite(temp_df[['X', 'Y', 'Z']].to_numpy(dtype=float)).all(axis=1).sum())

            self.import_info['mapping_x_col'] = xc
            self.import_info['mapping_y_col'] = yc
            self.import_info['mapping_z_col'] = zc
            self.import_info['mapping_required'] = False
            self.import_info['z_source_field'] = zc
            self.import_info['z_source_unit'] = z_unit

            out_cols = ['Z', 'X', 'Y']
            if '_z_down' in temp_df.columns:
                out_cols.append('_z_down')
            if '_matrix_row' in temp_df.columns and '_matrix_col' in temp_df.columns:
                temp_df['_matrix_row'] = temp_df['_matrix_row'].astype(int)
                temp_df['_matrix_col'] = temp_df['_matrix_col'].astype(int)
                out_cols += ['_matrix_row', '_matrix_col']
            if '_topology_row' in temp_df.columns and '_topology_col' in temp_df.columns:
                temp_df['_topology_row'] = temp_df['_topology_row'].astype(int)
                temp_df['_topology_col'] = temp_df['_topology_col'].astype(int)
                out_cols += ['_topology_row', '_topology_col']
            if (not self.import_info.get('native_full') and getattr(self, 'auto_sample_large_text', True) and
                    len(temp_df) > self._large_text_import_limit()):
                raise AssertionError(
                    f"映射后分析输入 {len(temp_df):,} 超过统一导入上限 "
                    f"{self._large_text_import_limit():,}；reader hard-cap 未生效。")
            self.df_raw = temp_df[out_cols]
            self.import_info['mapped_point_frame'] = uuid4().hex
            self.import_info['mapped_xyz_units'] = dict(zip('xyz', (x_unit, y_unit, z_unit)))
            derived_names = {item['name'] for item in getattr(self, 'derived_columns', [])}
            self.import_info['mapped_xyz_derived'] = bool(derived_names.intersection((xc, yc, zc)))
            self._update_smart_tolerance_recommendation(self.df_raw['Z'].to_numpy(dtype=float),
                                                        apply_value=not preserve_analysis_settings)
            self.import_info['valid_rows'] = len(self.df_raw)
            if not self.import_info.get('sampled'):
                self.import_info['source_valid_rows'] = len(self.df_raw)
                self.import_info['source_valid_rows_estimated'] = False
            self.import_info['analysis_rows'] = len(self.df_raw)
            if self.import_info.get('height_matrix'):
                self.import_info['analysis_points'] = len(self.df_raw)
                self.import_info['display_points'] = min(len(self.df_raw), self._display_limit())
            self.import_info['display_limit'] = self._display_limit()
            self._update_import_status_label()
            self._df_version += 1
            self._import_ui_stage(94, '正在执行滤波、ROI、平面拟合并准备视图')
            self._invalidate_smart_roi_runtime_cache(
                topology=True, masks=True, reason='数据或列映射已更新')
            if preserve_analysis_settings:
                self.canvas.ax3d.view_init(elev=DEFAULT_3D_ELEVATION, azim=DEFAULT_3D_AZIMUTH)
                self.manual_mask = np.ones(len(self.df_raw), dtype=bool)
                self.temp_selected_mask = np.zeros(len(self.df_raw), dtype=bool)
                self.manual_delete_operations = []
                self._manual_delete_mask_history = []
                self.pending_delete_operation = None
                self.current_coeffs = None
                self._trans_cache_key = None
                self._trans_cache_data = None
                self.update_analysis()
            else:
                self.reset_all(confirm=False, clear_optical=False)
            if getattr(self, '_import_dialog', None) is not None:
                self._import_mapping_ready = (self._point_selection_ready or
                                              self._pending_sigma_reanalysis)
            return True
        except Exception as e:
            self._workflow_notice("critical", "解析失败", str(e))
            return False
