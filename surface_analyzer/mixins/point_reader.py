"""Import pipeline helpers for point reader."""
import mmap
import re
import time
from pathlib import Path

from ..config import PERFORMANCE_POLICY, perf_event
from ..import_preflight import IMPORT_GUARD_POLICY
from ..task_control import TaskCancelled

import numpy as np
import pandas as pd


class PointReaderMixin:
    def _infer_xyz_column_indices(self, column_names, ncols):
        """Return unambiguous semantic XYZ columns, never guess positional columns."""
        if ncols < 3:
            return None
        manual = tuple(int(getattr(self, name, 0) or 0) - 1
                       for name in ('import_x_col', 'import_y_col', 'import_z_col'))
        if all(index >= 0 for index in manual):
            if len(set(manual)) != 3 or max(manual) >= int(ncols):
                raise ValueError("手动 X/Y/Z 列号必须互不重复且位于文件列范围内。")
            return manual
        names = list(column_names or [])[:ncols]
        semantics = self._header_semantics(names)
        if not semantics['unambiguous']:
            return None
        mapping = semantics['mapping']
        return mapping['x'], mapping['y'], mapping['z']

    def _infer_pixel_column_indices(self, column_names, ncols):
        manual = tuple(int(getattr(self, name, 0) or 0) - 1
                       for name in ('import_x_col', 'import_y_col', 'import_z_col'))
        if all(index >= 0 for index in manual):
            if len(set(manual)) != 3 or max(manual) >= int(ncols):
                raise ValueError("手动 PixelX/PixelY/Z 列号必须互不重复且位于文件列范围内。")
            return manual
        semantics = self._pixel_header_semantics(list(column_names or [])[:ncols])
        if semantics['unambiguous']:
            mapping = semantics['mapping']
            return mapping['x'], mapping['y'], mapping['z']
        if int(ncols) == 3 and all(re.fullmatch(r'Col\d+', str(name))
                                   for name in list(column_names or [])[:3]):
            return 0, 1, 2
        return None

    def _read_full_delimited_text_robust(self, path, enc, sep, ncols, column_names,
                                         data_line_no, progress=None, cancel_event=None):
        """Read one detected logical point table without requiring auxiliary fields to be numeric."""
        rows = []
        bad_rows = 0
        section_header_rows_skipped = 0
        consecutive_failures = 0
        checked_records = 0
        consumed_bytes = 0
        layout_mode = getattr(self, 'input_layout_mode', 'point_table')
        file_size = max(1, Path(path).stat().st_size)
        with open(path, 'r', encoding=enc, errors='ignore') as handle:
            for line_no, line in enumerate(handle):
                self._check_cancel(cancel_event)
                consumed_bytes += len(line.encode(enc, errors='ignore'))
                if line_no < int(data_line_no):
                    continue
                text = line.strip().lstrip('\ufeff')
                if not text or text.startswith('#'):
                    continue
                tokens = self._trim_trailing_empty_tokens(self._split_text_line(text, sep))
                if layout_mode == 'point_table' and self._looks_like_section_title_row(tokens, sep, ncols):
                    section_header_rows_skipped += 1
                    continue
                checked_records += 1
                if len(tokens) > int(ncols):
                    bad_rows += 1
                    consecutive_failures += 1
                    if consecutive_failures >= IMPORT_GUARD_POLICY.maximum_consecutive_failures:
                        raise ValueError("正文解析失败：连续多行与已识别列结构不匹配，已提前终止。")
                    continue
                if len(tokens) < int(ncols):
                    tokens.extend([''] * (int(ncols) - len(tokens)))
                valid_record = self._looks_like_point_record_row(tokens)
                if not valid_record and layout_mode == 'pixel_xy':
                    valid_record = self._looks_like_pixel_record_row(tokens)
                if not valid_record:
                    bad_rows += 1
                    consecutive_failures += 1
                else:
                    consecutive_failures = 0
                rows.append(tokens)
                if (checked_records == IMPORT_GUARD_POLICY.early_quality_window and
                        (checked_records - bad_rows) / checked_records <
                        IMPORT_GUARD_POLICY.early_minimum_valid_ratio):
                    raise ValueError("正文解析失败：开头数据有效率过低，已提前终止。")
                if progress is not None and len(rows) % 50000 == 0:
                    progress(min(78, 35 + int(40 * consumed_bytes / file_size)),
                             f"正在读取点表: {len(rows):,} 行")
        if not rows:
            raise ValueError("未读取到与已识别数据区匹配的点记录。")
        self.import_info['bad_rows'] = int(bad_rows)
        self.import_info['section_header_rows_skipped'] = int(section_header_rows_skipped)
        self.import_info['parser_engine'] = 'robust_line_parser'
        self.import_info['parser_integrity_checked'] = False
        self.import_info['parser_integrity_status'] = 'not_applicable'
        return pd.DataFrame(rows, columns=list(column_names))

    @classmethod
    def _canonical_point_tokens(cls, line, sep, ncols):
        """Return one physical row using the point-table canonical-width rules."""
        tokens = cls._split_text_line(line, sep)
        expected = int(ncols)
        # Empty fields beyond the semantic width are record terminators.  Keep
        # an empty field inside the semantic width because it is real data.
        while len(tokens) > expected and cls._is_missing_token(tokens[-1]):
            tokens.pop()
        if len(tokens) > expected:
            raise ValueError('field_count_mismatch')
        if len(tokens) < expected:
            tokens.extend([''] * (expected - len(tokens)))
        return [str(token) for token in tokens]

    def _validate_fast_parser_column_integrity(
            self, path, enc, sep, ncols, column_names, data_line_no, frame,
            cancel_event=None):
        """Verify source physical field i is still DataFrame column i."""
        expected_rows = int(len(frame))
        if list(frame.columns) != list(column_names) or frame.shape[1] != int(ncols):
            return False, 'field_count_mismatch'
        if not isinstance(frame.index, pd.RangeIndex) or not frame.index.equals(
                pd.RangeIndex(start=0, stop=expected_rows, step=1)):
            return False, 'column_integrity_mismatch'
        targets = ({0, expected_rows - 1, expected_rows // 4,
                    expected_rows // 2, (3 * expected_rows) // 4}
                   if expected_rows else set())
        check_section_titles = getattr(self, 'input_layout_mode', 'point_table') == 'point_table'
        logical_row = 0
        with open(path, 'r', encoding=enc, errors='ignore') as handle:
            for line_no, line in enumerate(handle):
                self._check_cancel(cancel_event)
                if line_no < int(data_line_no):
                    continue
                text = line.strip().lstrip('\ufeff')
                if not text or text.startswith('#'):
                    continue
                try:
                    tokens = self._canonical_point_tokens(text, sep, ncols)
                except Exception as exc:
                    reason = str(exc) if str(exc) else 'field_count_mismatch'
                    return False, reason
                if (check_section_titles
                        and (text[0] not in '0123456789+-.' or '' in tokens)
                        and self._looks_like_section_title_row(tokens, sep, ncols)):
                    return False, 'section_header_detected'
                if logical_row >= expected_rows:
                    return False, 'field_count_mismatch'
                if logical_row in targets:
                    values = [str(value) for value in frame.iloc[logical_row].tolist()]
                    aligned = all(
                        source == parsed or (
                            self._is_missing_token(source) and
                            self._is_missing_token(parsed))
                        for source, parsed in zip(tokens, values))
                    if not aligned:
                        return False, 'column_integrity_mismatch'
                logical_row += 1
        if logical_row != expected_rows:
            return False, 'field_count_mismatch'
        return True, 'passed'

    def _read_full_delimited_text(self, path, enc, sep, ncols, column_names,
                                  data_line_no, progress=None, cancel_event=None):
        """Use pandas' C tokenizer for a strict simple table, with lossless fallback."""
        started = time.perf_counter()
        if (not PERFORMANCE_POLICY.parser_fast_path_enabled or
                sep not in (',', '\t', ';', '|', r'\s+')):
            frame = self._read_full_delimited_text_robust(
                path, enc, sep, ncols, column_names, data_line_no,
                progress, cancel_event)
            perf_event('Parse', time.perf_counter()-started,
                       engine='robust_line_parser', rows=len(frame))
            return frame

        try:
            # Our robust parser supports one physical record per line. Quoted
            # rows may use the C engine only when quotes balance on every
            # physical line, preventing pandas from silently joining records.
            quoted = False
            with open(path, 'r', encoding=enc, errors='ignore') as handle:
                for line_no, line in enumerate(handle):
                    self._check_cancel(cancel_event)
                    if line_no < int(data_line_no):
                        continue
                    stripped = line.strip()
                    if stripped and not stripped.startswith('#') and '"' in line:
                        quoted = True
                        if line.count('"') % 2:
                            raise ValueError('multi-line quoted record requires robust parser')
                    if not quoted and line_no >= int(data_line_no) + 128:
                        break
            chunks = pd.read_csv(
                path, sep=sep, engine='c', encoding=enc,
                encoding_errors='ignore', header=None, names=list(column_names),
                skiprows=int(data_line_no), comment='#', skip_blank_lines=True,
                dtype=str, keep_default_na=False, na_filter=False,
                on_bad_lines='error', chunksize=100_000, index_col=False)
            frames = []
            rows_read = 0
            for chunk in chunks:
                self._check_cancel(cancel_event)
                frames.append(chunk)
                rows_read += len(chunk)
                if progress is not None:
                    progress(min(77, 35 + rows_read // 100_000),
                             f"正在解析数据: {rows_read:,} 行")
            frame = (pd.concat(frames, ignore_index=True) if frames else
                     pd.DataFrame(columns=list(column_names)))
            if frame.shape[1] != int(ncols):
                raise ValueError('fast parser column count mismatch')
            integrity_ok, integrity_status = self._validate_fast_parser_column_integrity(
                path, enc, sep, ncols, column_names, data_line_no, frame,
                cancel_event)
            self.import_info['parser_integrity_checked'] = True
            if not integrity_ok:
                raise ValueError(integrity_status)
            self.import_info['bad_rows'] = 0
            self.import_info['section_header_rows_skipped'] = 0
            self.import_info['parser_engine'] = 'pandas_c'
            self.import_info['parser_integrity_status'] = 'passed'
            self.import_info['parser_fast_fallback'] = ''
            if progress is not None:
                progress(78, f"C解析器已读取点表: {len(frame):,} 行")
            perf_event('Parse', time.perf_counter()-started,
                       engine='pandas_c', rows=len(frame))
            return frame
        except TaskCancelled:
            raise
        except Exception as exc:
            reason = str(exc) if str(exc) in {
                'column_integrity_mismatch', 'field_count_mismatch',
                'quote_mismatch', 'section_header_detected'} else type(exc).__name__
            self.import_info['parser_fast_fallback'] = reason
            frame = self._read_full_delimited_text_robust(
                path, enc, sep, ncols, column_names, data_line_no,
                progress, cancel_event)
            self.import_info['parser_engine'] = 'robust_fallback'
            self.import_info['parser_integrity_checked'] = True
            self.import_info['parser_integrity_status'] = 'fallback'
            self.import_info['parser_fast_fallback'] = reason
            perf_event('Parse', time.perf_counter()-started,
                       engine='robust_fallback', rows=len(frame),
                       reason=reason)
            return frame

    def _enforce_full_text_row_limit(self, frame, path, enc, sep, ncols,
                                     column_names, data_line_no, layout_mode,
                                     progress=None, cancel_event=None):
        """Apply the user-visible import cap even when the file is below its MB trigger."""
        limit = self._large_text_import_limit()
        if (not getattr(self, 'auto_sample_large_text', True) or
                len(frame) <= limit):
            return frame
        source_rows = int(len(frame))
        if layout_mode == 'pixel_xy':
            sampled = self._sample_large_pixel_text(
                path, enc, sep, ncols, column_names, data_line_no,
                progress, cancel_event)
        elif str(getattr(self, 'large_file_sample_method', 'file_position')) != 'file_position':
            sampled = self._sample_large_text(
                path, enc, sep, ncols, column_names, data_line_no,
                progress, cancel_event)
        else:
            positions = np.linspace(0, source_rows-1, limit, dtype=np.int64)
            sampled = frame.iloc[positions].reset_index(drop=True)
            self.import_info.update({
                'strategy': '记录数触发文件位置均匀采样',
                'sampled': True,
                'sample_method_key': 'file_position',
                'extrema_preserved': False,
                'import_rows': len(sampled),
                'source_record_rows': source_rows,
                'source_total_rows': source_rows,
                'source_total_rows_estimated': False,
                'large_file_mode': self._bigfile_mode_label(),
                'sample_method': self._sample_method_label('file_position'),
                'grid_count': 0,
                'notes': (f'{self._bigfile_mode_label()}模式 | 记录数 {source_rows:,} '
                          f'超过导入上限 {limit:,} | 文件位置均匀采样'),
            })
            self.last_import_note = (
                f'源文件共读取 {source_rows:,} 条记录，超过导入上限 {limit:,}；'
                f'已按文件位置均匀保留 {len(sampled):,} 条用于分析。')
        self.import_info['sampling_trigger'] = 'record_limit'
        self.import_info['source_record_rows'] = source_rows
        self.import_info['source_total_rows'] = source_rows
        self.import_info['source_total_rows_estimated'] = False
        return sampled

    def _sample_large_pixel_text(self, path, enc, sep, ncols, column_names,
                                 data_line_no, progress=None, cancel_event=None):
        indices = self._infer_pixel_column_indices(column_names, ncols)
        if indices is None:
            raise ValueError(
                "Pixel XY大文件无法唯一确定 PixelX/PixelY/Z 列；请在高级解析覆盖中填写列号。")
        x_idx, y_idx, z_idx = indices
        valid_count = 0
        missing_count = 0
        min_x = min_y = max_x = max_y = None

        def parse(line):
            text = line.strip().lstrip('\ufeff')
            if not text or text.startswith('#'):
                return None
            tokens = self._split_text_line(text, sep)
            if len(tokens) < ncols:
                tokens.extend([''] * (ncols - len(tokens)))
            try:
                px = float(tokens[x_idx]); py = float(tokens[y_idx])
                z = self._token_to_float(tokens[z_idx])
            except (ValueError, IndexError):
                return None
            if (not np.isfinite(px) or not np.isfinite(py)
                    or abs(px - round(px)) > 1e-6 or abs(py - round(py)) > 1e-6):
                return None
            return tokens[:ncols], int(round(px)), int(round(py)), float(z)

        file_size = max(1, Path(path).stat().st_size)
        consumed_bytes = 0
        with open(path, 'r', encoding=enc, errors='ignore') as handle:
            for line_no, line in enumerate(handle):
                self._check_cancel(cancel_event)
                consumed_bytes += len(line.encode(enc, errors='ignore'))
                if line_no < int(data_line_no):
                    continue
                parsed = parse(line)
                if parsed is None:
                    continue
                _, px, py, z = parsed
                min_x = px if min_x is None else min(min_x, px)
                min_y = py if min_y is None else min(min_y, py)
                max_x = px if max_x is None else max(max_x, px)
                max_y = py if max_y is None else max(max_y, py)
                if not np.isfinite(z):
                    missing_count += 1
                    continue
                valid_count += 1
                if progress is not None and valid_count % 100000 == 0:
                    progress(min(42, 20 + int(20 * consumed_bytes / file_size)),
                             f"正在预扫描 Pixel XY: {valid_count:,} 点")
        if valid_count < 3:
            raise ValueError("Pixel XY有效记录少于3条。")
        stride = max(1, int(np.ceil(np.sqrt(
            valid_count / max(1, self._large_text_import_limit())))))
        rows = []
        consumed_bytes = 0
        with open(path, 'r', encoding=enc, errors='ignore') as handle:
            for line_no, line in enumerate(handle):
                self._check_cancel(cancel_event)
                consumed_bytes += len(line.encode(enc, errors='ignore'))
                if line_no < int(data_line_no):
                    continue
                parsed = parse(line)
                if parsed is None:
                    continue
                tokens, px, py, z = parsed
                if not np.isfinite(z):
                    continue
                if ((px - min_x) % stride or (py - min_y) % stride):
                    continue
                rows.append(tokens + [py, px, (py - min_y) // stride,
                                      (px - min_x) // stride])
                if len(rows) >= self._large_text_import_limit():
                    break
                if progress is not None and len(rows) % 50000 == 0:
                    progress(min(78, 45 + int(30 * consumed_bytes / file_size)),
                             f"正在规则采样 Pixel XY: {len(rows):,} 点")
        if len(rows) < 3:
            raise ValueError("Pixel XY规则采样后有效点少于3条，请提高导入上限。")
        columns = list(column_names) + [
            '_matrix_row', '_matrix_col', '_topology_row', '_topology_col']
        frame = pd.DataFrame(rows, columns=columns)
        self.import_info.update({
            'strategy': 'Pixel XY规则stride采样导入',
            'source_format': '通用文本Pixel XY点表',
            'sampled': True,
            'sample_method_key': 'stride',
            'extrema_preserved': False,
            'import_rows': len(frame),
            'source_valid_rows': valid_count,
            'original_valid_points': valid_count,
            'missing_points': int(missing_count),
            'matrix_rows': int(max_y - min_y + 1),
            'matrix_cols': int(max_x - min_x + 1),
            'source_matrix_positions': int((max_y - min_y + 1) * (max_x - min_x + 1)),
            'analysis_points': len(frame),
            'stride_n': stride,
            'topology_method': 'sampled_matrix8',
            'notes': f'Pixel XY规则stride N={stride} | 原始 {valid_count:,} | 分析 {len(frame):,}',
        })
        self.last_import_note = self.import_info['notes']
        return frame

    def _max_safe_grid_side(self, max_rows):
        # 每格最多保留：代表点 + Z最小点 + Z最大点。
        return max(1, int(np.floor(np.sqrt(max(1, int(max_rows)) / 3.0))))

    def _auto_spatial_grid_side(self, valid_rows, max_rows):
        target_rows = max(1, min(int(valid_rows), int(max_rows)))
        target_cells = max(1, int(np.ceil(target_rows / 3.0)))
        return max(1, int(np.ceil(np.sqrt(target_cells))))

    def _sample_large_text(self, path, enc, sep, ncols, column_names=None,
                           data_line_no=0,
                           progress=None, cancel_event=None):
        method = getattr(self, 'large_file_sample_method', 'spatial_grid')
        if method == 'stride':
            method = 'file_position'
        if method == 'file_position':
            return self._sample_large_text_by_position(
                path, enc, sep, ncols, column_names, data_line_no,
                progress, cancel_event)
        if self._infer_xyz_column_indices(column_names, ncols) is None:
            reason = '表头无法唯一确定 X/Y/Z，已从空间网格采样降级为文件位置采样'
            self.import_info['sampling_downgraded'] = True
            self.import_info['sampling_downgrade_reason'] = reason
            if progress is None:
                self._show_status(reason, 12000)
            frame = self._sample_large_text_by_position(
                path, enc, sep, ncols, column_names, data_line_no,
                progress, cancel_event)
            self.import_info['notes'] = f"{self.import_info.get('notes', '')} | {reason}".strip(' |')
            self.last_import_note += f"\n{reason}；未静默使用前三列。"
            return frame
        return self._sample_large_text_by_spatial_grid(
            path, enc, sep, ncols, column_names, data_line_no,
            progress, cancel_event)

    def _sample_large_text_by_stride(self, path, enc, sep, ncols, column_names=None,
                                     data_line_no=0,
                                     progress=None, cancel_event=None):
        """倍率降采样：按有效数值行每 N 行取 1 行。速度快，但不保留局部 min/max。"""
        file_size = Path(path).stat().st_size
        stride = max(1, int(getattr(self, 'large_text_stride_n', 10)))
        max_rows = self._large_text_import_limit()
        rows = []
        valid_rows = 0

        with open(path, 'r', encoding=enc, errors='ignore') as fh:
            for line_no, line in enumerate(fh, start=1):
                self._check_cancel(cancel_event)
                if line_no <= int(data_line_no):
                    continue
                stripped = line.strip().lstrip('\ufeff')
                if not stripped or stripped.startswith('#'):
                    continue
                tokens = self._split_text_line(stripped, sep)
                if not self._looks_like_point_record_row(tokens):
                    continue
                values = list(tokens[:ncols])
                if len(values) < ncols:
                    values.extend([''] * (ncols - len(values)))
                valid_rows += 1
                if (valid_rows - 1) % stride == 0:
                    rows.append(values)
                    if len(rows) >= max_rows:
                        break
                if valid_rows % 100000 == 0:
                    if progress is not None:
                        progress(min(78, 30 + valid_rows // 100000),
                                 f"正在倍率采样: {valid_rows:,} 行")
                    else:
                        self._show_status(
                            f"倍率降采样: 已扫描 {valid_rows:,} 行 | 已取 {len(rows):,} 行 | N={stride}", 1000)
                        self._process_ui_events()

        if not rows:
            raise ValueError("倍率降采样未得到有效数值行，请检查文件格式或调小降采样倍率 N。")

        cols = column_names if column_names and len(column_names) == ncols else [f'Col{i+1}' for i in range(ncols)]
        df = pd.DataFrame(rows, columns=cols)
        self.last_import_note = (
            f"超大文本已按倍率降采样导入。\n"
            f"文件大小: {file_size / (1024 * 1024):.1f} MB | 触发阈值: {self.large_text_threshold_mb} MB\n"
            f"降采样倍率: N={stride}（每 {stride} 行取 1 行）\n"
            f"扫描有效行: {valid_rows:,} | 实际导入: {len(df):,} 行 | 导入上限: {max_rows:,}\n"
            f"注意: 倍率降采样不保留每格 Z min/max，PV/TTV 可能低估；最终复核建议使用空间网格采样。"
        )
        self.import_info.update({
            'strategy': '超大文本倍率降采样导入',
            'sampled': True,
            'sample_method_key': 'stride',
            'extrema_preserved': False,
            'import_rows': len(df),
            'source_valid_rows': valid_rows,
            'large_file_mode': self._bigfile_mode_label(),
            'sample_method': self._sample_method_label('stride'),
            'stride_n': stride,
            'notes': f"{self._bigfile_mode_label()}模式 | 倍率降采样 N={stride}"
        })
        return df

    def _sample_large_text_by_position(self, path, enc, sep, ncols, column_names=None,
                                       data_line_no=0,
                                       progress=None, cancel_event=None):
        """旧版超大文本预抽样：按文件字节位置均匀抽取数据行。"""
        file_size = Path(path).stat().st_size
        max_rows = self._large_text_import_limit()
        rows = []
        seen_starts = set()

        start_offset = 0
        if int(data_line_no) > 0:
            with open(path, 'rb') as raw_handle:
                for _ in range(int(data_line_no)):
                    if not raw_handle.readline():
                        break
                start_offset = raw_handle.tell()

        with open(path, 'rb') as fh:
            mm = mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ)
            try:
                offsets = np.linspace(start_offset, max(start_offset, file_size - 1),
                                      max_rows, dtype=np.int64)
                for i, offset in enumerate(offsets):
                    self._check_cancel(cancel_event)
                    offset = int(offset)
                    if offset <= 0:
                        start = 0
                    else:
                        start = mm.find(b'\n', offset)
                        if start < 0:
                            continue
                        start += 1
                    if start in seen_starts:
                        continue
                    seen_starts.add(start)
                    end = mm.find(b'\n', start)
                    if end < 0:
                        end = file_size
                    raw = mm[start:end].strip()
                    if not raw:
                        continue
                    line = raw.decode(enc, errors='ignore').strip().lstrip('\ufeff')
                    if not line or line.startswith('#'):
                        continue
                    tokens = self._split_text_line(line, sep)
                    if not self._looks_like_point_record_row(tokens):
                        continue
                    values = list(tokens[:ncols])
                    if len(values) < ncols:
                        values.extend([''] * (ncols - len(values)))
                    rows.append(values)
                    if i % 5000 == 0:
                        if progress is not None:
                            progress(45 + int(30 * (i + 1) / max(1, max_rows)),
                                     f"正在按文件位置采样: {i + 1:,}/{max_rows:,}")
                        if progress is None:
                            self._show_status(
                                f"正在抽样导入超大TXT: {i + 1:,}/{max_rows:,} | 已取有效行 {len(rows):,}", 1000)
                            self._process_ui_events()
            finally:
                mm.close()

        if not rows:
            raise ValueError("超大文本抽样未得到有效数值行，请检查文件格式或关闭自动抽样后重试。")

        cols = column_names if column_names and len(column_names) == ncols else [f'Col{i+1}' for i in range(ncols)]
        df = pd.DataFrame(rows, columns=cols)
        self.last_import_note = (
            f"超大文本已预抽样导入，避免全量读入导致卡死。\n"
            f"策略模式: {self._bigfile_mode_label()}\n"
            f"文件大小: {file_size / (1024 * 1024):.1f} MB\n"
            f"触发阈值: {self.large_text_threshold_mb} MB\n"
            f"抽样上限: {max_rows:,} 行\n"
            f"实际导入行数: {len(df):,} 行\n"
            f"抽样方式: 文件位置均匀采样。\n"
            f"缺测值标记({', '.join(sorted(self.MISSING_TEXT_TOKENS))})已按空值处理。\n"
            f"注意: 文件位置采样不保留全量极值，PV/TTV 为估计值，不可直接用于产线放行。"
        )
        self.import_info.update({
            'strategy': '超大文本文件位置采样导入',
            'sampled': True,
            'sample_method_key': 'file_position',
            'extrema_preserved': False,
            'import_rows': len(df),
            'large_file_mode': self._bigfile_mode_label(),
            'sample_method': self._sample_method_label('file_position'),
            'grid_count': 0,
            'notes': f"{self._bigfile_mode_label()}模式 | 文件位置采样 | 抽样上限 {max_rows:,} 行"
        })
        return df

    def _sample_large_text_by_spatial_grid(self, path, enc, sep, ncols, column_names=None,
                                           data_line_no=0,
                                           progress=None, cancel_event=None):
        """V3.8.3: 空间网格均匀采样。

        按 X/Y 分格，每格最多保留三类点：首个代表点、Z最小点、Z最大点。
        这样 TTV 的局部极值更不容易被采样丢掉；PV 仍以导入后的采样点参与拟合。
        """
        file_size = Path(path).stat().st_size
        max_rows = self._large_text_import_limit()
        inferred = self._infer_xyz_column_indices(column_names, ncols)
        if inferred is None:
            raise ValueError("空间网格采样需要能从表头唯一识别 X/Y/Z；当前列语义不明确。")
        x_idx, y_idx, z_idx = inferred
        cols = column_names if column_names and len(column_names) == ncols else [f'Col{i+1}' for i in range(ncols)]

        x_min = y_min = z_min = np.inf
        x_max = y_max = z_max = -np.inf
        valid_rows = 0

        def parse_numeric_line(line):
            stripped = line.strip().lstrip('\ufeff')
            if not stripped or stripped.startswith('#'):
                return None
            tokens = self._split_text_line(stripped, sep)
            if not self._looks_like_point_record_row(tokens):
                return None
            raw_values = list(tokens[:ncols])
            if len(raw_values) < ncols:
                raw_values.extend([''] * (ncols - len(raw_values)))
            numeric = [self._token_to_float(raw_values[index])
                       for index in (x_idx, y_idx, z_idx)]
            return raw_values, numeric

        with open(path, 'r', encoding=enc, errors='ignore') as fh:
            for line_no, line in enumerate(fh, start=1):
                self._check_cancel(cancel_event)
                if line_no <= int(data_line_no):
                    continue
                parsed = parse_numeric_line(line)
                if parsed is None:
                    continue
                _, (x, y, z) = parsed
                if not (np.isfinite(x) and np.isfinite(y) and np.isfinite(z)):
                    continue
                valid_rows += 1
                x_min = min(x_min, x); x_max = max(x_max, x)
                y_min = min(y_min, y); y_max = max(y_max, y)
                z_min = min(z_min, z); z_max = max(z_max, z)
                if valid_rows % 100000 == 0:
                    if progress is not None:
                        progress(min(44, 25 + valid_rows // 100000),
                                 f"正在预扫描空间范围: {valid_rows:,} 点")
                    if progress is None:
                        self._show_status(
                            f"空间网格采样预扫描: 已识别 {valid_rows:,} 个有效 XYZ 点", 1000)
                        self._process_ui_events()

        if valid_rows == 0:
            raise ValueError("空间网格采样未识别到有效 XYZ 点，请检查文件列顺序/缺测值或改用文件位置采样。")

        max_safe_side = self._max_safe_grid_side(max_rows)
        requested_side = int(getattr(self, 'large_text_grid_count', 0))
        auto_side = self._auto_spatial_grid_side(valid_rows, max_rows)
        if requested_side > 0:
            grid_side = min(requested_side, max_safe_side)
            grid_source = f"用户设定 {requested_side}×{requested_side}"
            if grid_side != requested_side:
                grid_source += f"，受导入上限约束实际使用 {grid_side}×{grid_side}"
        else:
            grid_side = min(auto_side, max_safe_side)
            grid_source = f"自动 {grid_side}×{grid_side}"

        x_span = x_max - x_min
        y_span = y_max - y_min

        def cell_index(x, y):
            if x_span <= 0:
                ix = 0
            else:
                ix = int((x - x_min) / x_span * grid_side)
                ix = min(max(ix, 0), grid_side - 1)
            if y_span <= 0:
                iy = 0
            else:
                iy = int((y - y_min) / y_span * grid_side)
                iy = min(max(iy, 0), grid_side - 1)
            return iy * grid_side + ix

        cells = {}
        scanned = 0
        with open(path, 'r', encoding=enc, errors='ignore') as fh:
            for line_no, line in enumerate(fh, start=1):
                self._check_cancel(cancel_event)
                if line_no <= int(data_line_no):
                    continue
                parsed = parse_numeric_line(line)
                if parsed is None:
                    continue
                values, (x, y, z) = parsed
                if not (np.isfinite(x) and np.isfinite(y) and np.isfinite(z)):
                    continue
                scanned += 1
                key = cell_index(x, y)
                state = cells.get(key)
                if state is None:
                    state = {'first': values, 'min_row': values, 'min_z': z, 'max_row': values, 'max_z': z}
                    cells[key] = state
                else:
                    if z < state['min_z']:
                        state['min_z'] = z
                        state['min_row'] = values
                    if z > state['max_z']:
                        state['max_z'] = z
                        state['max_row'] = values
                if scanned % 100000 == 0:
                    if progress is not None:
                        progress(min(78, 45 + int(30 * scanned / max(1, valid_rows))),
                                 f"正在空间网格采样: {scanned:,}/{valid_rows:,}")
                    if progress is None:
                        self._show_status(
                            f"空间网格采样落格: {scanned:,}/{valid_rows:,} | 已占用网格 {len(cells):,}", 1000)
                        self._process_ui_events()

        rows = []
        for key in sorted(cells):
            state = cells[key]
            seen_ids = set()
            for row_key in ('first', 'min_row', 'max_row'):
                row = state[row_key]
                if id(row) in seen_ids:
                    continue
                seen_ids.add(id(row))
                rows.append(row)

        if not rows:
            raise ValueError("空间网格采样未得到有效采样点，请检查文件格式或改用文件位置采样。")

        df = pd.DataFrame(rows, columns=cols)
        total_cells = grid_side * grid_side
        self.last_import_note = (
            f"超大文本已按空间网格均匀采样导入，避免全量读入导致卡死。\n"
            f"策略模式: {self._bigfile_mode_label()}\n"
            f"文件大小: {file_size / (1024 * 1024):.1f} MB\n"
            f"触发阈值: {self.large_text_threshold_mb} MB\n"
            f"原始有效XYZ点: {valid_rows:,} 点\n"
            f"网格设置: {grid_source}，总网格 {total_cells:,}，占用网格 {len(cells):,}\n"
            f"每格保留: 首个代表点 + Z最小点 + Z最大点\n"
            f"原始Z范围: {z_min:.6g} ~ {z_max:.6g}\n"
            f"导入上限: {max_rows:,} 行 | 实际导入: {len(df):,} 行\n"
            f"XYZ推断列: X={cols[x_idx]}, Y={cols[y_idx]}, Z={cols[z_idx]}\n"
            f"缺测值标记({', '.join(sorted(self.MISSING_TEXT_TOKENS))})已按空值处理。"
        )
        self.import_info.update({
            'strategy': '超大文本空间网格采样导入',
            'sampled': True,
            'sample_method_key': 'spatial_grid',
            'extrema_preserved': True,
            'import_rows': len(df),
            'source_valid_rows': valid_rows,
            'large_file_mode': self._bigfile_mode_label(),
            'sample_method': self._sample_method_label('spatial_grid'),
            'grid_count': grid_side,
            'grid_cells': total_cells,
            'occupied_grid_cells': len(cells),
            'notes': f"{self._bigfile_mode_label()}模式 | 空间网格 {grid_side}×{grid_side} | 占用 {len(cells):,} 格"
        })
        return df
