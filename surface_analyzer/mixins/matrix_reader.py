"""Import pipeline helpers for matrix reader."""
import re
import time
import unicodedata
from pathlib import Path

from ..import_preflight import IMPORT_GUARD_POLICY
from ..matrix_sampling import MatrixSampler, numeric_matrix_row, matrix_point_frame
from ..text_scan import prefix_lines, blank_record, PrefixSearchLimitError
from ..task_control import TaskCancelled

import numpy as np
import pandas as pd


class MatrixReaderMixin:
    @staticmethod
    def _normalize_unit_label(text, default_unit="µm"):
        raw = str(text or "").strip().lower().replace("μ", "µ")
        if raw in ("mm", "millimeter", "millimeters"):
            return "mm"
        if raw in ("um", "µm", "micron", "microns"):
            return "µm"
        return default_unit

    @staticmethod
    def _regular_numeric_sequence(values):
        arr = np.asarray(values, dtype=float)
        if arr.size < 3 or not np.all(np.isfinite(arr)):
            return False
        diffs = np.diff(arr)
        median = float(np.median(diffs))
        if abs(median) <= 1e-12 or not (np.all(diffs > 0) or np.all(diffs < 0)):
            return False
        atol = max(abs(median) * 0.05, 1e-9)
        return bool(np.allclose(diffs, median, rtol=0.05, atol=atol))

    def _prepare_height_matrix_layout(self, path, enc, layout, cancel_event=None, progress=None):
        """识别矩阵顶部列坐标、左侧行号和尾部空列，并返回标准 Z 区域布局。"""
        prepared = dict(layout)
        raw_ncols = int(prepared['ncols'])
        original_start = int(prepared['data_line_no'])
        sample_rows = []
        with open(path, 'r', encoding=enc, errors='ignore') as fh:
            for line_no, line in prefix_lines(path,enc,cancel_event,progress,'校验矩阵边界',budget_start_line=original_start):
                if line_no < original_start:
                    continue
                if len(sample_rows) >= 16:
                    break
                stripped = line.strip().lstrip('\ufeff')
                if not stripped:
                    continue
                tokens = self._split_matrix_line(line, prepared['sep'])
                if prepared.get('expected_cols') is not None:
                    tokens = self._normalize_matrix_tokens(tokens, int(prepared['expected_cols']))
                if len(tokens) != raw_ncols:
                    break
                sample_rows.append((line_no, tokens))

        value_start = 0
        coordinate_header = False
        data_start = original_start
        header = list(prepared.get('header_tokens') or [])
        axis_words = (
            'y/x', 'y\\x', 'x', 'x坐标', 'xcoordinate', 'row', 'index',
            '行号', '行', '列坐标', 'y坐标', 'ycoordinate')

        if header and len(header) == raw_ncols:
            first_label = str(header[0]).strip().lower().replace(' ', '')
            rest = [self._token_to_float(value) for value in header[1:]]
            if any(word in first_label for word in axis_words) and len(rest) >= 2:
                value_start = 1
                coordinate_header = True

        if sample_rows:
            first_tokens = sample_rows[0][1]
            rest = [self._token_to_float(value) for value in first_tokens[1:]]
            coordinate_values = rest[:-1] if rest and not np.isfinite(rest[-1]) else rest
            if (prepared.get('expected_cols') is None and self._is_missing_token(first_tokens[0]) and len(coordinate_values) >= 2
                    and self._regular_numeric_sequence(coordinate_values)
                    and any(np.isfinite(self._token_to_float(row[0])) for _,row in sample_rows[1:])):
                value_start = 1
                coordinate_header = True
                data_start = int(sample_rows[0][0]) + 1

        data_samples = [tokens for line_no, tokens in sample_rows if line_no >= data_start]
        first_column = [self._token_to_float(tokens[0]) for tokens in data_samples if tokens]
        integer_row_index = (
            len(first_column) >= 3 and self._regular_numeric_sequence(first_column)
            and np.allclose(first_column, np.round(first_column), rtol=0.0, atol=1e-9)
            and abs(abs(float(np.median(np.diff(first_column)))) - 1.0) <= 1e-9)
        if value_start == 0 and prepared.get('expected_cols') is None and raw_ncols >= 3 and integer_row_index:
            value_start = 1
            coordinate_header = True

        trailing_terminator = bool(
            coordinate_header and sample_rows and sample_rows[0][1]
            and self._is_missing_token(sample_rows[0][1][-1]))
        value_count = raw_ncols - value_start - int(trailing_terminator)
        prepared.update({
            'raw_ncols': raw_ncols,
            'ncols': value_count,
            'matrix_value_start': value_start,
            'matrix_coordinate_header': coordinate_header,
            'matrix_trailing_terminator': trailing_terminator,
            'detected_data_line_no': original_start,
            'data_line_no': data_start,
            'header_rows_skipped': data_start,
        })
        return prepared

    def _scan_height_matrix_metadata(self, path, enc, max_lines=50000,
                                     progress=None, cancel_event=None):
        """Normalize optional vendor metadata for the generic matrix parser."""
        result = {
            'expected_rows': None,
            'expected_cols': None,
            'pitch_x_um': float(getattr(self, 'height_matrix_pitch_x_um', 47.242)),
            'pitch_y_um': float(getattr(self, 'height_matrix_pitch_y_um', 47.242)),
            'z_unit': str(getattr(self, 'height_matrix_z_unit', 'µm')),
            'source_format': '通用Z矩阵',
            'invalid_values': [],
            'height_marker_line': None,
            'metadata': {},
            'detected_fields': [],
        }
        output_is_height = False
        keyence = False
        matrix_run_key = None
        matrix_run_count = 0
        first_numeric_line = None
        with open(path, 'r', encoding=enc, errors='strict') as handle:
            for line_no, raw_line in prefix_lines(path,enc,cancel_event,progress,'扫描矩阵元数据',
                    record_limit=max_lines,budget_start_line=self._configured_start_line('height_matrix')):
                self._check_cancel(cancel_event)
                text = raw_line.rstrip('\r\n').lstrip('\ufeff')
                stripped = text.strip()
                if blank_record(raw_line):
                    continue
                sep = self._detect_sep_from_line(text)
                metadata_tokens = self._split_text_line(text, sep)
                metadata_text = (' '.join(metadata_tokens) if sep != r'\s+' else stripped)
                normalized = unicodedata.normalize('NFKC', metadata_text).replace('μ', 'µ')
                lowered = normalized.lower()
                if sep != r'\s+':
                    tokens = self._split_matrix_line(raw_line, sep)
                    raw_token_count = len(tokens)
                    expected_cols = (result.get('expected_cols') or
                                     int(getattr(self, 'height_matrix_cols', 0) or 0) or None)
                    if expected_cols is not None:
                        if self._looks_like_matrix_coordinate_header(tokens, expected_cols):
                            if result.get('height_marker_line') is not None:
                                break
                            continue
                        tokens = self._normalize_matrix_tokens(tokens, int(expected_cols))
                    if (expected_cols is None or raw_token_count >= int(expected_cols)) and self._looks_like_matrix_row(
                            tokens, expected_cols,
                            allow_all_missing=(expected_cols is not None
                                               and raw_token_count >= int(expected_cols))):
                        if not any(np.isfinite(self._token_to_float(t)) for t in tokens):
                            if keyence and result.get('height_marker_line') is not None and expected_cols is not None:
                                result['body_separator'] = sep
                                break
                            continue
                        if first_numeric_line is None:
                            first_numeric_line = line_no
                            result['body_separator'] = sep
                        key = (sep, len(tokens))
                        matrix_run_count = matrix_run_count + 1 if key == matrix_run_key else 1
                        matrix_run_key = key
                        if result.get('height_marker_line') is not None and matrix_run_count >= 3:
                            break
                        # In explicit Z-matrix mode, three consecutive wide
                        # numeric rows are the body, not metadata. Stop before
                        # scanning millions of values a second time.
                        if matrix_run_count >= 3 and len(tokens) >= 4:
                            break
                        continue
                    matrix_run_key = None
                    matrix_run_count = 0
                if 'imagedatacsv' in lowered or 'keyence' in lowered or '基恩士' in lowered:
                    keyence = True
                if re.search(r'输出图像数据\s*[,;:\t=]?\s*高度', normalized, re.I):
                    output_is_height = True
                    result['height_marker_line'] = line_no
                elif normalized.strip() in ('高度', 'Height', 'HEIGHT'):
                    output_is_height = True
                    result['height_marker_line'] = line_no

                parts = [part.strip() for part in metadata_tokens if part.strip()]
                if len(parts) < 2:
                    parts = [part.strip() for part in re.split(r'[,;\t:=]+', normalized)
                             if part.strip()]
                if len(parts) >= 2:
                    if parts[0] in result['metadata'] or len(result['metadata']) < IMPORT_GUARD_POLICY.metadata_max_fields:
                        result['metadata'][parts[0][:256]] = ' | '.join(parts[1:])[:4096]
                    else:
                        result['metadata_truncated'] = True
                numbers = re.findall(r'[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?', normalized)
                value = float(numbers[-1]) if numbers else None
                if value is not None and re.search(r'(^|\W)水平(\W|$)', normalized):
                    result['expected_cols'] = int(round(value))
                    result['detected_fields'].append('水平')
                if value is not None and re.search(r'(^|\W)垂直(\W|$)', normalized):
                    result['expected_rows'] = int(round(value))
                    result['detected_fields'].append('垂直')
                if value is not None and re.search(r'xy\s*校准', lowered, re.I):
                    factor = 0.001 if re.search(r'(^|\W)nm(\W|$)', lowered) else (
                        1000.0 if re.search(r'(^|\W)mm(\W|$)', lowered) else 1.0)
                    result['pitch_x_um'] = value * factor
                    result['pitch_y_um'] = value * factor
                    result['detected_fields'].append('XY校准')

                pitch_hint = any(word in lowered for word in (
                    'pitch', 'pixel size', 'pixel spacing', 'resolution', 'spacing',
                    'interval', '间距', '像素尺寸', '分辨率', 'ピッチ'))
                x_hint = bool(re.search(r'(^|[^a-z])x([^a-z]|$)', lowered)) or '横向' in lowered
                y_hint = bool(re.search(r'(^|[^a-z])y([^a-z]|$)', lowered)) or '纵向' in lowered
                factor = 0.001 if re.search(r'(^|\W)nm(\W|$)', lowered) else (
                    1000.0 if re.search(r'(^|\W)mm(\W|$)', lowered) else 1.0)
                if value is not None and pitch_hint and x_hint:
                    result['pitch_x_um'] = value * factor
                    result['detected_fields'].append('Pitch X')
                elif value is not None and pitch_hint and y_hint:
                    result['pitch_y_um'] = value * factor
                    result['detected_fields'].append('Pitch Y')

                unit_context = ('单位' in normalized or 'unit' in lowered)
                if unit_context and (output_is_height or '高度' in normalized or 'z' in lowered):
                    if re.search(r'(^|\W)mm(\W|$)', lowered):
                        result['z_unit'] = 'mm'
                    elif re.search(r'(^|\W)(um|µm)(\W|$)', lowered.replace('μ', 'µ')):
                        result['z_unit'] = 'µm'
                    result['detected_fields'].append('Z单位')

                invalid_hint = any(word in lowered for word in (
                    'invalid', 'missing', 'no data', 'nodata', '无效', '缺测', '欠測', 'データなし'))
                if invalid_hint and value is not None:
                    result['invalid_values'].append(value)
                    result['detected_fields'].append('无效值')
        if keyence:
            result['source_format'] = 'Keyence VR ImageDataCsv'
        result['invalid_values'] = list(dict.fromkeys(result['invalid_values']))
        result['detected_fields'] = list(dict.fromkeys(result['detected_fields']))
        return result

    def _height_matrix_header_meta(self, path, enc, data_line_no):
        meta = self._scan_height_matrix_metadata(path, enc, max_lines=max(1, int(data_line_no)))
        source = ("表头: " + '/'.join(meta['detected_fields'])
                  if meta['detected_fields'] else "默认")
        return (meta['pitch_x_um'], meta['pitch_y_um'], meta['z_unit'],
                tuple(meta['invalid_values']), source)

    def _legacy_height_matrix_header_meta(self, path, enc, data_line_no):
        pitch_x = float(getattr(self, 'height_matrix_pitch_x_um', 47.242))
        pitch_y = float(getattr(self, 'height_matrix_pitch_y_um', 47.242))
        z_unit = str(getattr(self, 'height_matrix_z_unit', "µm"))
        invalid_values = []
        header_lines = []
        try:
            with open(path, 'r', encoding=enc, errors='ignore') as fh:
                for i, line in enumerate(fh):
                    if i >= data_line_no:
                        break
                    header_lines.append(line.strip())
        except Exception:
            return pitch_x, pitch_y, z_unit, tuple(invalid_values), "默认"

        detected = []
        for line in header_lines:
            lowered = line.lower().replace("μ", "µ")
            sep = self._detect_sep_from_line(line)
            parts = self._split_text_line(line, sep)
            numeric_values = re.findall(r'[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?', line)
            value = float(numeric_values[-1]) if numeric_values else None
            pitch_hint = any(word in lowered for word in (
                'pitch', 'pixel size', 'pixel spacing', 'resolution', 'spacing', 'interval',
                '间距', '像素尺寸', '分辨率', 'ピッチ'))
            x_hint = bool(re.search(r'(^|[^a-z])x([^a-z]|$)', lowered)) or '横向' in lowered
            y_hint = bool(re.search(r'(^|[^a-z])y([^a-z]|$)', lowered)) or '纵向' in lowered
            factor = 1.0
            if re.search(r'(^|[^a-z])nm([^a-z]|$)', lowered):
                factor = 0.001
            elif re.search(r'(^|[^a-z])mm([^a-z]|$)', lowered):
                factor = 1000.0
            if value is not None and pitch_hint and x_hint:
                pitch_x = value * factor
                detected.append('Pitch X')
            elif value is not None and pitch_hint and y_hint:
                pitch_y = value * factor
                detected.append('Pitch Y')

            z_unit_hint = (
                'z unit' in lowered or ('z' in lowered and any(w in lowered for w in ('unit', '单位', '単位')))
                or ('高度' in lowered and any(w in lowered for w in ('单位', '単位'))))
            if z_unit_hint:
                unit_text = parts[-1] if len(parts) >= 2 else line
                if re.search(r'(^|[^a-z])mm([^a-z]|$)', unit_text.lower()):
                    z_unit = 'mm'
                    detected.append('Z单位')
                elif re.search(r'(^|[^a-z])(um|µm)([^a-z]|$)', unit_text.lower().replace('μ', 'µ')):
                    z_unit = 'µm'
                    detected.append('Z单位')

            invalid_hint = any(word in lowered for word in (
                'invalid', 'missing', 'no data', 'nodata', '无效', '缺测', '欠測', 'データなし'))
            if invalid_hint and value is not None:
                invalid_values.append(value)
                detected.append('无效值')
        source = "表头: " + '/'.join(dict.fromkeys(detected)) if detected else "默认"
        return pitch_x, pitch_y, z_unit, tuple(dict.fromkeys(invalid_values)), source

    @staticmethod
    def _mask_matrix_missing_values(values, invalid_values=()):
        arr = np.asarray(values, dtype=float)
        if not arr.flags.writeable:
            arr = arr.copy()
        if invalid_values:
            for marker in invalid_values:
                atol = max(1e-9, abs(float(marker)) * 1e-9)
                arr[np.isclose(arr, float(marker), rtol=0.0, atol=atol)] = np.nan
        else:
            # 无表头声明时只兼容历史上实际使用过的精确哨兵，避免把真实深台阶静默删除。
            for marker in (-1000.0, -999.999):
                arr[np.isclose(arr, marker, rtol=0.0, atol=1e-9)] = np.nan
        return arr

    def _looks_like_height_matrix_layout(self, path, enc, layout, cancel_event=None, progress=None):
        """判断文本数据是否为二维高度矩阵，而不是普通 XYZ 表格。"""
        if not layout or int(layout.get('ncols', 0)) < 2:
            return False
        prepared = self._prepare_height_matrix_layout(path, enc, layout, cancel_event, progress)
        if int(prepared.get('ncols', 0)) < 2:
            return False
        layout.update(prepared)
        header = [str(x).strip().lower() for x in (layout.get('header_tokens') or [])]
        if header and self._header_semantics(header)['unambiguous']:
            return False
        if ((layout.get('matrix_metadata') or {}).get('source_format') == 'Keyence VR ImageDataCsv'
                and layout.get('expected_cols') == int(layout['ncols'])):
            # Vendor dimensions anchor sparse/all-missing logical rows. The
            # full streaming parser still validates every row and valid point.
            return True

        target_cols = int(layout['ncols'])
        raw_cols = int(layout.get('raw_ncols', target_cols))
        value_start = int(layout.get('matrix_value_start', 0))
        good_rows = 0
        scanned = 0
        try:
            with open(path, 'r', encoding=enc, errors='ignore') as fh:
                for line_no, line in prefix_lines(path,enc,cancel_event,progress,'验证矩阵布局',budget_start_line=int(layout['data_line_no'])):
                    if line_no % 32 == 0:
                        self._check_cancel(cancel_event)
                    if line_no < int(layout['data_line_no']):
                        continue
                    stripped = line.strip().lstrip('\ufeff')
                    if not stripped:
                        continue
                    tokens = self._split_matrix_line(line, layout['sep'])
                    if layout.get('expected_cols') is not None:
                        tokens = self._normalize_matrix_tokens(tokens, int(layout['expected_cols']))
                    scanned += 1
                    values = self._normalize_matrix_tokens(
                        tokens, target_cols, value_start,
                        bool(layout.get('matrix_trailing_terminator', False)))
                    if len(tokens) == raw_cols and self._looks_like_matrix_row(values, target_cols):
                        good_rows += 1
                    if scanned >= 16:
                        break
        except (TaskCancelled,PrefixSearchLimitError):
            raise
        except Exception:
            return False
        return good_rows >= 3

    def _height_matrix_dataframe(self, z_values, rows_count, cols_count, pitch_x_um, pitch_y_um,
                                 invalid_values=()):
        arr = self._mask_matrix_missing_values(np.asarray(z_values, dtype=float), invalid_values)
        valid = np.isfinite(arr)
        if not np.any(valid):
            raise ValueError("高度矩阵未识别到有效 Z 数据。")
        rr, cc = np.nonzero(valid)
        pitch_x_mm = float(pitch_x_um) / 1000.0
        pitch_y_mm = float(pitch_y_um) / 1000.0
        return pd.DataFrame({
            'X': cc.astype(float) * pitch_x_mm,
            'Y': (float(rows_count - 1) - rr.astype(float)) * pitch_y_mm,
            'Z': arr[rr, cc],
            '_matrix_row': rr.astype(int),
            '_matrix_col': cc.astype(int),
            '_topology_row': rr.astype(int),
            '_topology_col': cc.astype(int),
        })

    def _parse_height_matrix_line(self, line, sep, ncols, value_start=0,
                                  invalid_values=(), trailing_terminator=False,
                                  allow_trailing_padding=False):
        if not str(line).strip():
            return None
        fast = numeric_matrix_row(line, sep, int(ncols), int(value_start), trailing_terminator)
        if fast is not None:
            return self._mask_matrix_missing_values(fast, invalid_values)
        tokens = self._split_matrix_line(line, sep)
        raw_values = list(tokens)
        if trailing_terminator and raw_values and self._is_missing_token(raw_values[-1]):
            raw_values.pop()
        raw_values = raw_values[int(value_start):]
        allow_all_missing = (
            len(raw_values) >= int(ncols)
            and all(self._is_missing_token(token) for token in raw_values)
        )
        try:
            values_tokens = self._normalize_matrix_tokens(
                tokens, ncols if allow_trailing_padding else None,
                value_start, trailing_terminator)
        except ValueError:
            return None
        if not allow_trailing_padding:
            if len(values_tokens) != int(ncols):
                return None
        if len(values_tokens) < int(ncols):
            return None
        values_tokens = values_tokens[:int(ncols)]
        values = self._matrix_row_to_float(
            values_tokens, ncols, minimum_numeric=1,
            allow_all_missing=allow_all_missing)
        if values is None:
            return None
        return self._mask_matrix_missing_values(values, invalid_values)

    def _iter_height_matrix_rows(self, path, enc, layout, invalid_values=(),
                                  progress=None, cancel_event=None):
        """Preserve internal physical blanks after a confirmed matrix origin.

        Trailing plain blanks are formatting unless dimensions confirm missing
        rows. Width-carrying empty CSV/Tab records are always logical rows once
        the matrix begins. No tokens or source records are compressed.
        """
        ncols = int(layout['ncols'])
        start = int(layout['data_line_no'])
        end = layout.get('data_end_line_no')
        expected = layout.get('expected_rows_hard')
        if expected is None and (layout.get('matrix_metadata') or {}).get('source_format') == 'Keyence VR ImageDataCsv':
            expected = layout.get('expected_rows')
        blank = np.full(ncols,np.nan)
        blank.flags.writeable = False
        pending = 0
        pending_start = 0
        emitted = 0
        started = bool(layout.get('blank_origin_explicit'))
        with open(path,'r',encoding=enc,errors='strict') as handle:
            for line_no,line in enumerate(handle):
                self._check_cancel(cancel_event)
                if line_no < start:
                    if progress is not None and line_no % 4096 == 0:
                        progress(20,f'正在定位矩阵正文：已跳过 {line_no+1:,} 物理行（可取消）')
                    continue
                if end is not None and line_no >= int(end):
                    if expected is not None and emitted + pending < int(expected) and line.strip():
                        raise ValueError(f'矩阵正文第 {line_no+1:,} 物理行在声明矩阵范围内结构不匹配，未压缩或重排矩阵。')
                    break
                if not line.strip():
                    if started:
                        if not pending:pending_start=line_no
                        pending += 1
                    continue
                values = self._parse_height_matrix_line(line,layout['sep'],ncols,
                    int(layout.get('matrix_value_start',0)),invalid_values,
                    bool(layout.get('matrix_trailing_terminator',False)),bool(layout.get('expected_cols')))
                if values is None:
                    if started:
                        raise ValueError(f'矩阵正文第 {line_no+1:,} 物理行结构不匹配；已停止，未压缩或重排矩阵。')
                    continue
                started = True
                for offset in range(pending):
                    self._check_cancel(cancel_event)
                    emitted += 1
                    yield pending_start+offset,blank
                pending = 0
                emitted += 1
                yield line_no,values
        if expected is not None and 0 < int(expected)-emitted <= pending:
            for offset in range(int(expected)-emitted):
                self._check_cancel(cancel_event)
                yield pending_start+offset,blank

    def _prescan_height_matrix(self, path, enc, layout, invalid_values=(),
                               progress=None, cancel_event=None,
                               capture_limit=None, sampler=None):
        started = time.perf_counter()
        ncols = int(layout['ncols'])
        expected_rows = layout.get('expected_rows')
        expected_rows_hard = layout.get('expected_rows_hard')
        row_count = 0
        valid_points = 0
        z_min = np.inf
        z_max = -np.inf
        captured_rows = []
        capture_active = capture_limit is None or int(capture_limit) > 0
        captured_points = []
        point_capture_active = capture_limit is not None and int(capture_limit) > 0
        for line_no, values in self._iter_height_matrix_rows(
                path,enc,layout,invalid_values,progress,cancel_event):
            if sampler is not None:
                sampler.add(row_count, values)
            row_count += 1
            if capture_active:
                if (capture_limit is None or
                        row_count * ncols <= int(capture_limit)):
                    captured_rows.append(values)
                else:
                    captured_rows.clear()
                    capture_active = False
            finite = values[np.isfinite(values)]
            valid_points += int(finite.size)
            if point_capture_active:
                if valid_points <= int(capture_limit):
                    cols = np.flatnonzero(np.isfinite(values))
                    if len(cols):
                        captured_points.append(np.column_stack(
                            (np.full(len(cols), row_count - 1), cols, values[cols])))
                else:
                    captured_points.clear()
                    point_capture_active = False
            if finite.size:
                z_min = min(z_min, float(np.min(finite)))
                z_max = max(z_max, float(np.max(finite)))
            if progress is not None and (row_count % 64 == 0 or row_count == expected_rows):
                if expected_rows:
                    fraction = min(1.0, row_count / max(1, int(expected_rows)))
                    progress(20 + int(25 * fraction),
                             f"正在单遍校验并采样矩阵: {row_count:,}/{int(expected_rows):,} 行")
                else:
                    progress(min(44, 20 + row_count // 100),
                             f"正在单遍校验并采样矩阵: {row_count:,} 行")
        if row_count == 0 or valid_points == 0:
            raise ValueError("Z Matrix 未识别到有效的连续二维数据区。")
        if expected_rows_hard is not None and row_count != int(expected_rows_hard):
            raise ValueError(
                f"Z Matrix 行数与用户设定冲突："
                f"用户指定 {int(expected_rows_hard):,} 行，"
                f"实际识别 {row_count:,} 行。")
        result = {
            'matrix_rows': row_count,
            'matrix_cols': ncols,
            'source_matrix_positions': row_count * ncols,
            'original_valid_points': valid_points,
            'z_min': z_min,
            'z_max': z_max,
            'scan_seconds': time.perf_counter() - started,
        }
        if capture_active and len(captured_rows) == row_count:
            result['z_values'] = np.asarray(captured_rows, dtype=float)
        elif point_capture_active and captured_points:
            result['point_records'] = np.concatenate(captured_points)
        if sampler is not None:
            result['sampler'] = sampler
        return result

    def _sample_height_matrix_array(self, values, pitch_x_um, pitch_y_um,
                                    invalid_values=(), method=None):
        arr = self._mask_matrix_missing_values(np.asarray(values, dtype=float), invalid_values)
        valid_points = int(np.isfinite(arr).sum())
        if valid_points == 0:
            raise ValueError("高度矩阵未识别到有效 Z 数据。")
        max_points = self._large_text_import_limit()
        method = str(method or getattr(self, 'large_file_sample_method', 'file_position'))
        if method in ('file_position', 'stride'):
            stride = max(1, int(getattr(self, 'large_text_stride_n', 10)))
            while (int(np.ceil(arr.shape[0] / stride)) *
                   int(np.ceil(arr.shape[1] / stride)) > max_points):
                stride *= 2
            self.import_info['stride_n'] = stride
            rr, cc = np.mgrid[0:arr.shape[0]:stride, 0:arr.shape[1]:stride]
            rr, cc = rr.ravel(), cc.ravel()
            keep = np.isfinite(arr[rr, cc])
            rr, cc = rr[keep], cc[keep]
            extrema_preserved = False
            method_key = 'stride'
        else:
            max_side = self._max_safe_grid_side(max_points)
            requested = int(getattr(self, 'large_text_grid_count', 0))
            side = min(requested if requested > 0 else self._auto_spatial_grid_side(valid_points, max_points),
                       max_side)
            row_edges = np.linspace(0, arr.shape[0], side + 1, dtype=int)
            col_edges = np.linspace(0, arr.shape[1], side + 1, dtype=int)
            selected = []
            for iy in range(side):
                for ix in range(side):
                    block = arr[row_edges[iy]:row_edges[iy + 1], col_edges[ix]:col_edges[ix + 1]]
                    finite = np.argwhere(np.isfinite(block))
                    if finite.size == 0:
                        continue
                    block_values = block[finite[:, 0], finite[:, 1]]
                    picks = [0, int(np.argmin(block_values)), int(np.argmax(block_values))]
                    seen = set()
                    for pick in picks:
                        r = int(row_edges[iy] + finite[pick, 0])
                        c = int(col_edges[ix] + finite[pick, 1])
                        if (r, c) not in seen:
                            selected.append((r, c)); seen.add((r, c))
            rr = np.asarray([item[0] for item in selected], dtype=int)
            cc = np.asarray([item[1] for item in selected], dtype=int)
            extrema_preserved = True
            method_key = 'spatial_grid'
        pitch_x_mm = float(pitch_x_um) / 1000.0
        pitch_y_mm = float(pitch_y_um) / 1000.0
        frame = pd.DataFrame({
            'X': cc.astype(float) * pitch_x_mm,
            'Y': (float(arr.shape[0] - 1) - rr.astype(float)) * pitch_y_mm,
            'Z': arr[rr, cc],
            '_matrix_row': rr,
            '_matrix_col': cc,
        })
        if method_key == 'stride':
            frame['_topology_row'] = (rr // stride).astype(int)
            frame['_topology_col'] = (cc // stride).astype(int)
        return frame, method_key, extrema_preserved

    def _sample_large_height_matrix_by_stride(self, path, enc, sep, ncols, data_line_no,
                                              pitch_x_um, pitch_y_um, z_unit, meta_source,
                                              data_end_line_no=None, value_start=0, invalid_values=(),
                                              prescan=None, progress=None, cancel_event=None,
                                              trailing_terminator=False, allow_padding=False):
        file_size = Path(path).stat().st_size
        stride = max(1, int(getattr(self, 'large_text_stride_n', 10)))
        max_rows = self._large_text_import_limit()

        def parse_matrix_line(line):
            return self._parse_height_matrix_line(
                line, sep, ncols, value_start, invalid_values,
                trailing_terminator, allow_padding)

        if prescan is None:
            temp_layout = {
                'sep': sep, 'ncols': ncols, 'data_line_no': data_line_no,
                'data_end_line_no': data_end_line_no, 'matrix_value_start': value_start,
                'matrix_trailing_terminator': trailing_terminator,
                'expected_cols': ncols if allow_padding else None,
            }
            prescan = self._prescan_height_matrix(
                path, enc, temp_layout, invalid_values, progress, cancel_event)
        row_count = int(prescan['matrix_rows'])
        valid_points = int(prescan['original_valid_points'])

        if row_count == 0 or valid_points == 0:
            raise ValueError("高度矩阵倍率降采样未识别到有效数据。")

        while (int(np.ceil(row_count / stride)) * int(np.ceil(ncols / stride)) > max_rows):
            stride *= 2
        pitch_x_mm = float(pitch_x_um) / 1000.0
        pitch_y_mm = float(pitch_y_um) / 1000.0
        rows = []
        matrix_row = 0
        matrix_started = False
        z_min = np.inf
        z_max = -np.inf
        with open(path, 'r', encoding=enc, errors='ignore') as fh:
            for line_no, line in enumerate(fh):
                self._check_cancel(cancel_event)
                if line_no < data_line_no:
                    continue
                if data_end_line_no is not None and line_no >= data_end_line_no:
                    break
                values = parse_matrix_line(line)
                if values is None:
                    if matrix_started:
                        break
                    continue
                matrix_started = True
                if matrix_row % stride == 0:
                    for col_idx in range(0, ncols, stride):
                        z = float(values[col_idx])
                        if not np.isfinite(z):
                            continue
                        x = float(col_idx) * pitch_x_mm
                        y = float(row_count - 1 - matrix_row) * pitch_y_mm
                        rows.append([x, y, z, int(matrix_row), int(col_idx)])
                        z_min = min(z_min, z)
                        z_max = max(z_max, z)
                        if len(rows) >= max_rows:
                            break
                matrix_row += 1
                if len(rows) >= max_rows:
                    break
                if progress is not None and matrix_row % 64 == 0:
                    progress(45 + int(30 * matrix_row / max(1, row_count)),
                             f"正在采样高度矩阵: {matrix_row:,}/{row_count:,} 行")

        if not rows:
            raise ValueError("高度矩阵倍率降采样未得到有效点，请调小降采样倍率 N。")

        df = pd.DataFrame(rows, columns=['X', 'Y', 'Z', '_matrix_row', '_matrix_col'])
        df['_topology_row'] = (df['_matrix_row'].to_numpy(dtype=int) // stride)
        df['_topology_col'] = (df['_matrix_col'].to_numpy(dtype=int) // stride)
        self.last_import_note = (
            f"VR/基恩士高度矩阵已按倍率降采样导入。\n"
            f"数据起始行: {data_line_no + 1} | 跳过前置说明: {data_line_no} 行\n"
            f"文件大小: {file_size / (1024 * 1024):.1f} MB | 矩阵尺寸: {row_count:,} × {ncols:,}\n"
            f"降采样倍率: N={stride}（行列每 {stride} 个像素取 1 点）\n"
            f"Pitch: X={pitch_x_um:g}µm, Y={pitch_y_um:g}µm（{meta_source}）| Z单位: {z_unit}\n"
            f"有效点: {valid_points:,} | 实际导入: {len(df):,} 点 | Z范围(采样后): {z_min:.6g} ~ {z_max:.6g}\n"
            f"注意: 倍率降采样不保留每格 Z min/max，PV/TTV 可能低估；最终复核建议使用空间网格采样。"
        )
        self.import_info.update({
            'strategy': '高度矩阵倍率降采样导入',
            'source_format': '文本Z矩阵',
            'sampled': True,
            'sample_method_key': 'stride',
            'extrema_preserved': False,
            'height_matrix': True,
            'import_rows': len(df),
            'source_valid_rows': valid_points,
            'source_matrix_positions': row_count * ncols,
            'original_valid_points': valid_points,
            'analysis_points': len(df),
            'display_points': min(len(df), self._display_limit()),
            'matrix_rows': row_count,
            'matrix_cols': ncols,
            'matrix_pitch_x_um': float(pitch_x_um),
            'matrix_pitch_y_um': float(pitch_y_um),
            'sampling_pitch_x_um': float(pitch_x_um),
            'sampling_pitch_y_um': float(pitch_y_um),
            'sampling_pitch_source': meta_source,
            'matrix_z_unit': z_unit,
            'z_source_field': '矩阵高度值',
            'z_source_unit': z_unit,
            'matrix_data_start_row': data_line_no + 1,
            'matrix_header_rows_skipped': data_line_no,
            'search_start_row': int(getattr(self, 'import_search_start_row', 0)),
            'matrix_invalid_values': list(invalid_values),
            'large_file_mode': self._bigfile_mode_label(),
            'sample_method': self._sample_method_label('stride'),
            'stride_n': stride,
            'notes': f"高度矩阵 | 倍率降采样 N={stride} | Pitch {pitch_x_um:g}/{pitch_y_um:g}µm"
        })
        return df

    def _sample_large_height_matrix(self, path, enc, sep, ncols, data_line_no,
                                    pitch_x_um, pitch_y_um, z_unit, meta_source,
                                    data_end_line_no=None, value_start=0, invalid_values=(),
                                    prescan=None, progress=None, cancel_event=None,
                                    trailing_terminator=False, allow_padding=False):
        file_size = Path(path).stat().st_size
        max_rows = self._large_text_import_limit()

        def parse_matrix_line(line):
            return self._parse_height_matrix_line(
                line, sep, ncols, value_start, invalid_values,
                trailing_terminator, allow_padding)

        if prescan is None:
            temp_layout = {
                'sep': sep, 'ncols': ncols, 'data_line_no': data_line_no,
                'data_end_line_no': data_end_line_no, 'matrix_value_start': value_start,
                'matrix_trailing_terminator': trailing_terminator,
                'expected_cols': ncols if allow_padding else None,
            }
            prescan = self._prescan_height_matrix(
                path, enc, temp_layout, invalid_values, progress, cancel_event)
        row_count = int(prescan['matrix_rows'])
        valid_points = int(prescan['original_valid_points'])
        z_min = float(prescan['z_min'])
        z_max = float(prescan['z_max'])

        if row_count == 0 or valid_points == 0:
            raise ValueError("高度矩阵大文件采样未识别到有效数据。")

        max_safe_side = self._max_safe_grid_side(max_rows)
        requested_side = int(getattr(self, 'large_text_grid_count', 0))
        auto_side = self._auto_spatial_grid_side(valid_points, max_rows)
        if requested_side > 0:
            grid_side = min(requested_side, max_safe_side)
            grid_source = f"用户设定 {requested_side}×{requested_side}"
            if grid_side != requested_side:
                grid_source += f"，实际使用 {grid_side}×{grid_side}"
        else:
            grid_side = min(auto_side, max_safe_side)
            grid_source = f"自动 {grid_side}×{grid_side}"

        def cell_index(row_idx, col_idx):
            ix = int(col_idx / max(1, ncols - 1) * grid_side) if ncols > 1 else 0
            iy = int(row_idx / max(1, row_count - 1) * grid_side) if row_count > 1 else 0
            ix = min(max(ix, 0), grid_side - 1)
            iy = min(max(iy, 0), grid_side - 1)
            return iy * grid_side + ix

        pitch_x_mm = float(pitch_x_um) / 1000.0
        pitch_y_mm = float(pitch_y_um) / 1000.0
        cells = {}
        matrix_row = 0
        matrix_started = False
        with open(path, 'r', encoding=enc, errors='ignore') as fh:
            for line_no, line in enumerate(fh):
                self._check_cancel(cancel_event)
                if line_no < data_line_no:
                    continue
                if data_end_line_no is not None and line_no >= data_end_line_no:
                    break
                values = parse_matrix_line(line)
                if values is None:
                    if matrix_started:
                        break
                    continue
                matrix_started = True
                finite_cols = np.where(np.isfinite(values))[0]
                for col_idx in finite_cols:
                    z = float(values[col_idx])
                    x = float(col_idx) * pitch_x_mm
                    y = (float(row_count - 1 - matrix_row)) * pitch_y_mm
                    row = [x, y, z, int(matrix_row), int(col_idx)]
                    key = cell_index(matrix_row, int(col_idx))
                    state = cells.get(key)
                    if state is None:
                        cells[key] = {'first': row, 'min_row': row, 'min_z': z, 'max_row': row, 'max_z': z}
                    else:
                        if z < state['min_z']:
                            state['min_z'] = z
                            state['min_row'] = row
                        if z > state['max_z']:
                            state['max_z'] = z
                            state['max_row'] = row
                matrix_row += 1
                if progress is not None and matrix_row % 64 == 0:
                    progress(45 + int(30 * matrix_row / max(1, row_count)),
                             f"正在采样高度矩阵: {matrix_row:,}/{row_count:,} 行")

        rows = []
        for key in sorted(cells):
            state = cells[key]
            seen = set()
            for row_key in ('first', 'min_row', 'max_row'):
                row = state[row_key]
                row_id = (row[3], row[4])
                if row_id in seen:
                    continue
                seen.add(row_id)
                rows.append(row)
        if not rows:
            raise ValueError("高度矩阵空间采样未得到有效采样点。")

        df = pd.DataFrame(rows, columns=['X', 'Y', 'Z', '_matrix_row', '_matrix_col'])
        total_cells = grid_side * grid_side
        self.last_import_note = (
            f"VR/基恩士高度矩阵已按空间网格采样导入。\n"
            f"数据起始行: {data_line_no + 1} | 跳过前置说明: {data_line_no} 行\n"
            f"文件大小: {file_size / (1024 * 1024):.1f} MB | 触发阈值: {self.large_text_threshold_mb} MB\n"
            f"矩阵尺寸: {row_count:,} × {ncols:,} | 有效点: {valid_points:,}\n"
            f"Pitch: X={pitch_x_um:g}µm, Y={pitch_y_um:g}µm（{meta_source}）| Z单位: {z_unit}\n"
            f"网格设置: {grid_source}，总网格 {total_cells:,}，占用网格 {len(cells):,}\n"
            f"每格保留: 首个代表点 + Z最小点 + Z最大点 | Z范围: {z_min:.6g} ~ {z_max:.6g}\n"
            f"实际导入: {len(df):,} 点。"
        )
        self.import_info.update({
            'strategy': '高度矩阵空间网格采样导入',
            'source_format': '文本Z矩阵',
            'sampled': True,
            'sample_method_key': 'spatial_grid',
            'extrema_preserved': True,
            'height_matrix': True,
            'import_rows': len(df),
            'source_valid_rows': valid_points,
            'source_matrix_positions': row_count * ncols,
            'original_valid_points': valid_points,
            'analysis_points': len(df),
            'display_points': min(len(df), self._display_limit()),
            'matrix_rows': row_count,
            'matrix_cols': ncols,
            'matrix_pitch_x_um': float(pitch_x_um),
            'matrix_pitch_y_um': float(pitch_y_um),
            'sampling_pitch_x_um': float(pitch_x_um),
            'sampling_pitch_y_um': float(pitch_y_um),
            'sampling_pitch_source': meta_source,
            'matrix_z_unit': z_unit,
            'z_source_field': '矩阵高度值',
            'z_source_unit': z_unit,
            'matrix_data_start_row': data_line_no + 1,
            'matrix_header_rows_skipped': data_line_no,
            'search_start_row': int(getattr(self, 'import_search_start_row', 0)),
            'matrix_invalid_values': list(invalid_values),
            'large_file_mode': self._bigfile_mode_label(),
            'sample_method': self._sample_method_label('spatial_grid'),
            'grid_count': grid_side,
            'grid_cells': total_cells,
            'occupied_grid_cells': len(cells),
            'notes': f"高度矩阵 | {grid_side}×{grid_side} 网格 | Pitch {pitch_x_um:g}/{pitch_y_um:g}µm"
        })
        return df

    def _read_height_matrix_table(self, path, enc, layout, file_size,
                                  progress=None, cancel_event=None):
        metadata = dict(layout.get('matrix_metadata') or self._scan_height_matrix_metadata(
            path, enc, progress=progress, cancel_event=cancel_event))
        expected_cols = metadata.get('expected_cols')
        if expected_cols is not None and int(layout['ncols']) != int(expected_cols):
            raise ValueError(
                f"Z Matrix 列数与表头冲突：表头声明 {int(expected_cols):,} 列，"
                f"实际识别 {int(layout['ncols']):,} 列。")
        layout['expected_cols'] = int(expected_cols) if expected_cols is not None else None
        declared_rows = metadata.get('expected_rows')
        manual_rows = int(getattr(self, 'height_matrix_rows', 0) or 0)
        layout['expected_rows'] = declared_rows
        layout['expected_rows_hard'] = manual_rows if manual_rows > 0 else None
        from .. import matrix_source
        from ..format_extensions import ReadContext
        if matrix_source.enabled(self):
            return matrix_source.text_grid(self,path,enc,layout,metadata,ReadContext(progress,cancel_event))
        pitch_x, pitch_y, pitch_source = self._resolve_matrix_pitch(metadata)
        z_override = str(getattr(self, 'import_z_unit', 'auto'))
        z_unit = z_override if z_override != 'auto' else str(metadata['z_unit'])
        invalid_values = tuple(metadata.get('invalid_values') or ())
        meta_source = pitch_source
        auto_sample = bool(getattr(self, 'auto_sample_large_text', True))
        point_threshold = int(getattr(self, 'matrix_analysis_threshold', 400_000))
        sampler = (MatrixSampler(
            int(layout['ncols']), self._large_text_import_limit(),
            getattr(self, 'large_file_sample_method', 'file_position'),
            getattr(self, 'large_text_stride_n', 10),
            getattr(self, 'large_text_grid_count', 0)) if auto_sample else None)
        if progress is not None:
            progress(20, f"正在单遍校验并采样矩阵 | 原始像素 X={pitch_x:g} / Y={pitch_y:g} µm/像素（{pitch_source}）")
        prescan = self._prescan_height_matrix(
            path, enc, layout, invalid_values, progress, cancel_event,
            capture_limit=(min(point_threshold, self._large_text_import_limit()) if auto_sample else None),
            sampler=sampler)
        rows_count = int(prescan['matrix_rows'])
        cols_count = int(prescan['matrix_cols'])
        valid_points = int(prescan['original_valid_points'])
        large_matrix = (file_size >= self._large_text_threshold_bytes()
                        or valid_points > point_threshold
                        or valid_points > self._large_text_import_limit())
        sampled = bool(auto_sample and large_matrix)
        self.import_info['matrix_parse_passes'] = 1
        if sampled:
            frame = sampler.frame(pitch_x, pitch_y)
            self.import_info.update({
                'strategy': '高度矩阵单遍校验与采样', 'sampled': True,
                'sample_method_key': sampler.method,
                'extrema_preserved': sampler.method == 'spatial_grid',
                'stride_n': sampler.stride if sampler.method == 'stride' else None,
                'grid_count': sampler.side if sampler.method == 'spatial_grid' else None,
                'z_min': float(prescan['z_min']), 'z_max': float(prescan['z_max']),
            })
        else:
            z_values = prescan.get('z_values')
            point_records = prescan.get('point_records')
            if z_values is None and point_records is None:
                self.import_info['matrix_parse_passes'] = 2
                matrix_rows = []
                for line_no, values in self._iter_height_matrix_rows(
                        path,enc,layout,invalid_values,progress,cancel_event):
                    matrix_rows.append(values)
                    if progress is not None and len(matrix_rows) % 64 == 0:
                        progress(45 + int(30 * len(matrix_rows) / max(1, rows_count)),
                                 f"正在读取高度矩阵: {len(matrix_rows):,}/{rows_count:,} 行")
                z_values = np.asarray(matrix_rows, dtype=float)
            else:
                self.import_info['matrix_parse_passes'] = 1
            if z_values is not None and z_values.shape != (rows_count, cols_count):
                raise ValueError(
                    f"Z Matrix 完整性校验失败：预扫描为 {rows_count}×{cols_count}，"
                    f"实际读取为 {z_values.shape[0]}×{z_values.shape[1] if z_values.ndim == 2 else 0}。")
            if progress is not None:
                progress(78, "正在生成矩阵物理坐标")
            if point_records is not None:
                frame = matrix_point_frame(point_records, rows_count, pitch_x, pitch_y)
                frame['_topology_row'] = frame['_matrix_row']
                frame['_topology_col'] = frame['_matrix_col']
            else:
                frame = self._height_matrix_dataframe(
                    z_values, rows_count, cols_count, pitch_x, pitch_y, invalid_values)
            self.import_info.update({
                'strategy': '高度矩阵全量读取', 'sampled': False,
                'sample_method_key': 'full', 'extrema_preserved': True,
            })

        analysis_points = len(frame)
        self.import_info['matrix_scan_seconds'] = prescan.get('scan_seconds', 0.0)
        source_format = str(metadata.get('source_format') or '通用Z矩阵')
        row_count_mismatch = bool(
            declared_rows is not None and rows_count != int(declared_rows))
        row_warning = (
            f"表头声明 {int(declared_rows):,} 行，实际正文 {rows_count:,} 行，"
            "已按实际矩阵正文导入。"
            if row_count_mismatch else "")
        self.import_info.update({
            'source_format': source_format,
            'height_matrix': True,
            'import_rows': analysis_points,
            'source_matrix_positions': rows_count * cols_count,
            'source_record_rows': rows_count,
            'source_valid_rows': valid_points,
            'original_valid_points': valid_points,
            'analysis_points': analysis_points,
            'display_points': min(analysis_points, self._display_limit()),
            'matrix_rows': rows_count,
            'matrix_cols': cols_count,
            'declared_rows': (int(declared_rows) if declared_rows is not None else None),
            'actual_rows': rows_count,
            'manual_expected_rows': (manual_rows if manual_rows > 0 else None),
            'row_count_mismatch': row_count_mismatch,
            'matrix_pitch_x_um': pitch_x,
            'matrix_pitch_y_um': pitch_y,
            'sampling_pitch_x_um': pitch_x,
            'sampling_pitch_y_um': pitch_y,
            'sampling_pitch_source': meta_source,
            'matrix_z_unit': z_unit,
            'z_source_field': '矩阵高度值',
            'z_source_unit': z_unit,
            'matrix_data_start_row': int(layout['data_line_no']) + 1,
            'matrix_header_rows_skipped': int(layout['data_line_no']),
            'search_start_row': int(getattr(self, 'import_search_start_row', 0)),
            'matrix_coordinate_header': bool(layout.get('matrix_coordinate_header')),
            'matrix_invalid_values': list(invalid_values),
            'matrix_metadata': metadata,
            'layout_candidate_count': int(layout.get('candidate_count', 1)),
            'matrix_analysis_threshold': point_threshold,
            'topology_method': ('sampled_matrix8'
                                if self.import_info.get('sample_method_key') == 'stride'
                                else ('matrix8' if self.import_info.get('sample_method_key') == 'full'
                                      else 'Delaunay/adaptive kNN')),
        })
        trigger = []
        if file_size >= self._large_text_threshold_bytes():
            trigger.append('文件大小')
        if valid_points > point_threshold:
            trigger.append('有效点数')
        if valid_points > self._large_text_import_limit():
            trigger.append('导入点数上限')
        self.import_info['notes'] = (
            f"{source_format} {rows_count}×{cols_count} | 有效 {valid_points:,} | "
            f"分析 {analysis_points:,} | Pitch {pitch_x:g}/{pitch_y:g}µm"
            + (f" | 采样触发: {'+'.join(trigger)}" if sampled else "")
            + (f" | 警告: {row_warning}" if row_warning else ""))
        self.last_import_note = (
            f"{source_format} 已{'抽样' if sampled else '全量'}导入；矩阵 {rows_count:,}×{cols_count:,}，"
            f"有效 {valid_points:,} 点，参与分析 {analysis_points:,} 点；"
            f"跳过前置说明: {int(layout['data_line_no'])} 行；"
            f"Pitch X={pitch_x:g}µm / Y={pitch_y:g}µm（{meta_source}），Z单位 {z_unit}。"
            + (f" {row_warning}" if row_warning else ""))
        if progress is not None:
            progress(85, "Z Matrix 解析完成，正在初始化分析数据")
        return frame
