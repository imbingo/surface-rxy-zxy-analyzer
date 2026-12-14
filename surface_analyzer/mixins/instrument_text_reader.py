"""Import pipeline helpers for instrument text reader."""
import random
import re
import shlex

import numpy as np
import pandas as pd


class InstrumentTextReaderMixin:
    @staticmethod
    def _reservoir_add(reservoir, item, seen_count, limit, rng):
        if len(reservoir) < limit:
            reservoir.append(item)
            return
        replacement = rng.randrange(seen_count)
        if replacement < limit:
            reservoir[replacement] = item

    def _read_zygo_xyz(self, path, enc, file_size, progress=None, cancel_event=None):
        """Parse Zygo XYZ Data File - Format 1 without numeric-width heuristics."""
        self._check_cancel(cancel_event)
        if progress is not None:
            progress(12, "正在读取 Zygo 表头")
        with open(path, 'r', encoding=enc, errors='strict') as handle:
            header = [handle.readline().rstrip('\r\n') for _ in range(14)]
        if not header or header[0].strip().lstrip('\ufeff') != 'Zygo XYZ Data File - Format 1':
            raise ValueError("当前文件不是 Zygo XYZ Data File - Format 1。请检查导入类型或文件内容。")

        try:
            phase_tokens = shlex.split(header[3], posix=True)
            if len(phase_tokens) < 4:
                raise ValueError
            origin_x = int(float(phase_tokens[0]))
            origin_y = int(float(phase_tokens[1]))
            phase_width = int(float(phase_tokens[2]))
            phase_height = int(float(phase_tokens[3]))
            if phase_width <= 0 or phase_height <= 0:
                raise ValueError
        except (ValueError, IndexError) as exc:
            raise ValueError("Zygo 第4行 PhaseOrigin/PhaseWidth/PhaseHeight 解析失败。") from exc

        try:
            camera_tokens = shlex.split(header[7], posix=True)
            if len(camera_tokens) < 8:
                raise ValueError
            camera_res_m = float(camera_tokens[6])
            float(camera_tokens[7])  # 固定第8字段是时间戳，只校验，不参与分辨率识别。
            if not np.isfinite(camera_res_m) or camera_res_m <= 0:
                raise ValueError
            camera_res_um = camera_res_m * 1e6
        except (ValueError, IndexError) as exc:
            raise ValueError(
                "Zygo 第8行 CameraRes 解析失败；格式要求 CameraRes 为引号感知分词后的第7字段，时间戳为第8字段。") from exc

        if str(getattr(self, 'pitch_source', 'manual')) == 'auto':
            pitch_x = pitch_y = float(camera_res_um)
            pitch_source = 'Zygo CameraRes'
        else:
            pitch_x = float(self.height_matrix_pitch_x_um)
            pitch_y = float(self.height_matrix_pitch_y_um)
            pitch_source = '用户手动'
        mismatch_x = (pitch_source == '用户手动' and
                      abs(pitch_x - camera_res_um) / camera_res_um > 0.01)
        mismatch_y = (pitch_source == '用户手动' and
                      abs(pitch_y - camera_res_um) / camera_res_um > 0.01)
        pitch_warning = ''
        if mismatch_x or mismatch_y:
            pitch_warning = (
                f"手动采样间距 X/Y={pitch_x:g}/{pitch_y:g} µm/点与 CameraRes "
                f"{camera_res_um:.4g} µm/点相差超过1%；坐标仍按手动值生成。")

        auto_sample = bool(getattr(self, 'auto_sample_large_text', True))
        sampled = bool(auto_sample and (
            file_size >= self._large_text_threshold_bytes() or
            phase_width * phase_height > self._large_text_import_limit()))
        method = str(getattr(self, 'large_file_sample_method', 'file_position'))
        if method == 'stride':
            method = 'file_position'
        max_rows = self._large_text_import_limit()
        rows = []
        cells = {}
        rng = random.Random(0)
        valid_count = missing_count = bad_count = body_rows = 0
        in_body = False
        body_closed = False

        if sampled and method == 'spatial_grid':
            max_safe_side = self._max_safe_grid_side(max_rows)
            requested = int(getattr(self, 'large_text_grid_count', 0))
            auto_side = self._auto_spatial_grid_side(phase_width * phase_height, max_rows)
            grid_side = min(requested if requested > 0 else auto_side, max_safe_side)
        else:
            grid_side = 0

        def grid_key(pixel_x, pixel_y):
            ix = int((pixel_x - origin_x) / max(phase_width, 1) * grid_side)
            iy = int((pixel_y - origin_y) / max(phase_height, 1) * grid_side)
            ix = min(max(ix, 0), grid_side - 1)
            iy = min(max(iy, 0), grid_side - 1)
            return iy * grid_side + ix

        with open(path, 'r', encoding=enc, errors='ignore') as handle:
            for line_no, line in enumerate(handle, start=1):
                self._check_cancel(cancel_event)
                text = line.strip().lstrip('\ufeff')
                if text == '#':
                    if not in_body:
                        in_body = True
                    else:
                        body_closed = True
                        break
                    continue
                if not in_body or not text:
                    continue
                body_rows += 1
                tokens = re.split(r'\s+', text)
                if len(tokens) >= 4 and tokens[2].lower() == 'no' and tokens[3].lower() == 'data':
                    try:
                        pixel_x = int(float(tokens[0])); pixel_y = int(float(tokens[1]))
                    except ValueError:
                        bad_count += 1
                        continue
                    missing_count += 1
                    if not sampled:
                        rows.append((body_rows, [
                            (pixel_x - origin_x) * pitch_x / 1000.0,
                            (pixel_y - origin_y) * pitch_y / 1000.0,
                            np.nan, pixel_y, pixel_x]))
                    continue
                if len(tokens) < 3:
                    bad_count += 1
                    continue
                try:
                    pixel_x = int(float(tokens[0])); pixel_y = int(float(tokens[1]))
                    z_um = float(tokens[2])
                except ValueError:
                    bad_count += 1
                    continue
                if not np.isfinite(z_um):
                    bad_count += 1
                    continue
                valid_count += 1
                values = [
                    (pixel_x - origin_x) * pitch_x / 1000.0,
                    (pixel_y - origin_y) * pitch_y / 1000.0,
                    z_um, pixel_y, pixel_x]
                item = (body_rows, values)
                if not sampled:
                    rows.append(item)
                elif method == 'file_position':
                    self._reservoir_add(rows, item, valid_count, max_rows, rng)
                else:
                    key = grid_key(pixel_x, pixel_y)
                    state = cells.get(key)
                    if state is None:
                        cells[key] = {'first': item, 'min': item, 'max': item}
                    else:
                        if z_um < state['min'][1][2]: state['min'] = item
                        if z_um > state['max'][1][2]: state['max'] = item
                if progress is not None and body_rows % 100000 == 0:
                    progress(min(78, 25 + int(
                        50 * body_rows / max(1, phase_width * phase_height))),
                        f"正在读取 Zygo 数据: {body_rows:,}/{phase_width * phase_height:,}")

        if not in_body or not body_closed:
            raise ValueError("Zygo 正文边界不完整：必须存在两个独立的 # 分隔行。")
        if valid_count < 3:
            raise ValueError("Zygo 正文有效高度点少于3个。")
        if sampled and method == 'spatial_grid':
            rows = []
            for key in sorted(cells):
                unique = {}
                for item in (cells[key]['first'], cells[key]['min'], cells[key]['max']):
                    unique[item[0]] = item
                rows.extend(unique.values())
        rows.sort(key=lambda item: item[0])
        frame = pd.DataFrame([item[1] for item in rows],
                             columns=['X', 'Y', 'Z', '_matrix_row', '_matrix_col'])
        if not sampled:
            frame['_topology_row'] = frame['_matrix_row'].to_numpy(dtype=int)
            frame['_topology_col'] = frame['_matrix_col'].to_numpy(dtype=int)
        if progress is not None:
            progress(85, "Zygo 已转换为物理坐标和像素拓扑")

        expected = phase_width * phase_height
        note_parts = [
            f"Zygo {phase_width}×{phase_height}",
            f"有效 {valid_count:,}", f"缺测 {missing_count:,}", f"坏行 {bad_count:,}",
            f"Pitch {pitch_x:g}/{pitch_y:g}µm（{pitch_source}）",
            f"CameraRes {camera_res_um:.4g}µm/点",
        ]
        if pitch_warning:
            note_parts.append("Pitch偏差>1%")
        strategy = 'Zygo XYZ全量读取'
        sample_key = 'full'
        extrema = True
        if sampled and method == 'file_position':
            strategy = 'Zygo XYZ文件位置流式采样'
            sample_key = 'file_position'
            extrema = False
        elif sampled:
            strategy = 'Zygo XYZ空间网格流式采样'
            sample_key = 'spatial_grid'
        metadata = {
            'PhaseOriginX': origin_x, 'PhaseOriginY': origin_y,
            'PhaseWidth': phase_width, 'PhaseHeight': phase_height,
            'CameraRes_m_per_point': camera_res_m,
            'CameraRes_timestamp': camera_tokens[7],
        }
        self.import_info.update({
            'strategy': strategy,
            'source_format': 'Zygo XYZ Data File - Format 1',
            'sampled': sampled,
            'sample_method_key': sample_key,
            'extrema_preserved': extrema,
            'import_rows': len(frame),
            'source_valid_rows': valid_count,
            'source_record_rows': body_rows,
            'valid_rows': valid_count,
            'missing_points': missing_count,
            'bad_rows': bad_count,
            'height_matrix': False,
            'matrix_rows': phase_height,
            'matrix_cols': phase_width,
            'phase_origin_x': origin_x,
            'phase_origin_y': origin_y,
            'sampling_pitch_x_um': pitch_x,
            'sampling_pitch_y_um': pitch_y,
            'sampling_pitch_source': pitch_source,
            'matrix_pitch_x_um': pitch_x,
            'matrix_pitch_y_um': pitch_y,
            'detected_camera_res_um': camera_res_um,
            'z_source_field': 'Z height',
            'z_source_unit': 'µm',
            'metadata': metadata,
            'notes': ' | '.join(note_parts),
        })
        # Numerical points may omit No Data, but optical mapping must retain
        # the entire declared pixel lattice, including blank borders and holes.
        pitch_mm = [pitch_x / 1000., pitch_y / 1000.]
        self.import_info['source_grid'] = dict(
            shape=[phase_height, phase_width], pitch=pitch_mm, origin=[0., 0.])
        # XYZ coordinates above are local to PhaseOrigin; a full-camera photo
        # therefore starts at the negative phase offset in that same frame.
        try:
            camera_dims = shlex.split(header[8], posix=True)
            camera_width, camera_height = map(int, camera_dims[:2])
            if (camera_width > 0 and camera_height > 0 and origin_x >= 0 and origin_y >= 0
                    and origin_x + phase_width <= camera_width
                    and origin_y + phase_height <= camera_height):
                self.import_info['camera_grid'] = dict(
                    shape=[camera_height, camera_width], pitch=pitch_mm,
                    origin=[-origin_x*pitch_mm[0], -origin_y*pitch_mm[1]])
        except (ValueError, IndexError):
            pass  # Missing camera FOV does not invalidate usable height data.
        self.last_import_note = '；'.join(note_parts) + ('。' + pitch_warning if pitch_warning else '')
        return frame

    def _read_multi_column_excel(self, path, raw):
        """Read Excel point tables with optional metadata, comments, blank rows and section titles."""
        candidates = []
        run = None
        header_candidate = None
        scan_start = self._configured_start_line(self.input_layout_mode)

        def finish_run():
            nonlocal run
            if run is not None and len(run['rows']) >= 1:
                score = len(run['rows']) * run['ncols']
                candidates.append(dict(run, score=score))
            run = None

        for row_index in range(scan_start, len(raw)):
            values = raw.iloc[row_index].tolist()
            tokens = self._trim_trailing_empty_tokens(
                ['' if pd.isna(value) else str(value).strip() for value in values])
            if not tokens or not any(tokens):
                finish_run()
                continue
            first = str(tokens[0]).strip()
            is_comment = first.startswith('#')
            if is_comment:
                comment_tokens = list(tokens)
                comment_tokens[0] = first[1:].strip()
                possible = self._header_candidate_info(comment_tokens, 'excel')
                if possible and possible['confidence'] == 'semantic':
                    possible['line_no'] = row_index
                    header_candidate = possible
                finish_run()
                continue
            if self._looks_like_point_record_row(tokens):
                same_run = run is not None and run['ncols'] == len(tokens) and row_index == run['end'] + 1
                if not same_run:
                    finish_run()
                    selected_header = None
                    if header_candidate and len(header_candidate['tokens']) == len(tokens):
                        selected_header = dict(header_candidate)
                    run = {
                        'start': row_index,
                        'end': row_index,
                        'ncols': len(tokens),
                        'rows': [tokens],
                        'header': selected_header,
                        'numeric_mask': tuple(bool(np.isfinite(self._token_to_float(t))) for t in tokens),
                    }
                else:
                    run['rows'].append(tokens)
                    run['end'] = row_index
                header_candidate = None
                continue
            finish_run()
            possible = self._header_candidate_info(tokens, 'excel')
            if possible:
                possible['line_no'] = row_index
                header_candidate = possible
            elif not (header_candidate is not None and header_candidate.get('confidence') == 'semantic'):
                header_candidate = None
        finish_run()

        if not candidates:
            raise ValueError("Excel中未找到有效的XYZ点表数据行（每行至少三个数值字段）。")
        best = dict(max(candidates, key=lambda item: item['score']))
        matching = [
            item for item in candidates
            if item['ncols'] == best['ncols']
            and item.get('numeric_mask') == best.get('numeric_mask')
        ]
        if len(matching) > 1:
            earliest = min(matching, key=lambda item: item['start'])
            if earliest['start'] < best['start']:
                best['start'] = earliest['start']
                if earliest.get('header') is not None:
                    best['header'] = earliest['header']
        header_info = best.get('header')
        columns = (list(header_info['tokens']) if header_info else
                   [f'Col{i+1}' for i in range(best['ncols'])])
        table_rows = []
        section_header_rows_skipped = 0
        for row_index in range(best['start'], len(raw)):
            raw_values = raw.iloc[row_index].tolist()
            trimmed = self._trim_trailing_empty_tokens(
                ['' if pd.isna(value) else str(value).strip() for value in raw_values])
            if not trimmed or not any(trimmed):
                continue
            if str(trimmed[0]).strip().startswith('#'):
                section_header_rows_skipped += 1
                continue
            if self._looks_like_section_title_row(trimmed, 'excel', best['ncols']):
                section_header_rows_skipped += 1
                continue
            tokens = trimmed[:best['ncols']]
            if len(tokens) < best['ncols']:
                tokens.extend([''] * (best['ncols'] - len(tokens)))
            table_rows.append(tokens)
        frame = pd.DataFrame(table_rows or best['rows'], columns=columns)
        header_row = header_info.get('line_no') if header_info else None
        metadata = {}
        for row_index in range(best['start']):
            if header_row is not None and row_index == header_row:
                continue
            values = raw.iloc[row_index].tolist()
            items = [str(value).strip() for value in values if not pd.isna(value) and str(value).strip()]
            if items:
                metadata[f'HeaderLine{row_index + 1}'] = ' | '.join(items)
        note_text = f"Excel数据区第 {best['start'] + 1} 行开始 | 表头 {header_info['confidence'] if header_info else 'generated'}"
        if section_header_rows_skipped:
            note_text += f" | 跳过分段标题 {section_header_rows_skipped} 行"
        self.import_info.update({
            'strategy': 'Excel点表数据区读取',
            'source_format': 'Excel XYZ点表',
            'sampled': False,
            'sample_method_key': 'full',
            'extrema_preserved': True,
            'import_rows': len(frame),
            'section_header_rows_skipped': int(section_header_rows_skipped),
            'header_source_line': (header_row + 1) if header_row is not None else None,
            'header_confidence': header_info['confidence'] if header_info else 'generated',
            'header_source': 'excel_multi_column',
            'header_auto_mapping': dict(header_info.get('mapping', {})) if header_info else {},
            'header_unit_hints': dict(header_info.get('unit_hints', {})) if header_info else {},
            'metadata': metadata,
            'preamble_rows_skipped': int(best['start']),
            'notes': note_text,
        })
        self.last_import_note = (
            f"Excel点表从第 {best['start'] + 1} 行开始；"
            f"表头来源：{('第 ' + str(header_row + 1) + ' 行') if header_row is not None else '自动生成'}。")
        return frame

    @staticmethod
    def _precitec_column_index(columns, expected):
        target = re.sub(r'\s+', ' ', expected.strip()).casefold()
        for index, column in enumerate(columns):
            value = re.sub(r'\s+', ' ', str(column).strip()).casefold()
            if value == target:
                return index
        raise ValueError(f"Precitec字段缺失: {expected}")

    def _read_precitec_fss(self, path, enc, file_size, progress=None, cancel_event=None):
        """Parse Precitec FSS Explorer semicolon point tables and retain all columns."""
        self._check_cancel(cancel_event)
        if progress is not None:
            progress(12, "正在扫描 Precitec 表头和扫描参数")
        header_line_no = None
        columns = None
        preamble = []
        with open(path, 'r', encoding=enc, errors='ignore') as handle:
            for line_no, line in enumerate(handle, start=1):
                self._check_cancel(cancel_event)
                text = line.strip().lstrip('\ufeff')
                if text.startswith('#Encoder V;'):
                    columns = self._trim_trailing_empty_tokens(
                        self._split_text_line(text[1:], ';'))
                    header_line_no = line_no
                    break
                if text:
                    preamble.append(text)
                if line_no >= 50000:
                    break
        if not columns or header_line_no is None:
            raise ValueError("已识别 Precitec FSS 文件，但未找到 '#Encoder V;...' 字段行。")
        columns = self._dedupe_header_tokens(columns)
        x_idx = self._precitec_column_index(columns, 'X Pos [mm]')
        y_idx = self._precitec_column_index(columns, 'Y Pos [mm]')
        z_idx = self._precitec_column_index(columns, 'Thickness 1')

        header_text = '\n'.join(preamble)
        points_match = re.search(r'PointsPerLine\s*:\s*(\d+)', header_text, re.I)
        lines_match = re.search(r'NumberOfLines\s*:\s*(\d+)', header_text, re.I)
        points_per_line = int(points_match.group(1)) if points_match else None
        number_of_lines = int(lines_match.group(1)) if lines_match else None
        expected_points = (points_per_line * number_of_lines
                           if points_per_line is not None and number_of_lines is not None else None)

        def iter_records():
            record_index = 0
            with open(path, 'r', encoding=enc, errors='ignore') as handle:
                for line_no, line in enumerate(handle, start=1):
                    self._check_cancel(cancel_event)
                    if line_no <= header_line_no:
                        continue
                    text = line.strip()
                    if not text or text.startswith('#'):
                        continue
                    current_index = record_index
                    record_index += 1
                    if progress is not None and record_index % 100000 == 0:
                        denominator = max(1, expected_points or record_index + 1)
                        progress(min(78, 25 + int(50 * record_index / denominator)),
                                 f"正在读取 Precitec 数据: {record_index:,}")
                    tokens = self._trim_trailing_empty_tokens(
                        self._split_text_line(text, ';'))
                    if len(tokens) != len(columns):
                        yield current_index, line_no, None
                        continue
                    try:
                        xyz = (float(tokens[x_idx]), float(tokens[y_idx]), float(tokens[z_idx]))
                    except ValueError:
                        yield current_index, line_no, None
                        continue
                    if not all(np.isfinite(value) for value in xyz):
                        yield current_index, line_no, None
                        continue
                    yield current_index, line_no, tokens

        auto_sample = bool(getattr(self, 'auto_sample_large_text', True))
        sampled = bool(auto_sample and (
            file_size >= self._large_text_threshold_bytes() or
            (expected_points is not None and
             expected_points > self._large_text_import_limit())))
        method = str(getattr(self, 'large_file_sample_method', 'file_position'))
        if method == 'stride': method = 'file_position'
        max_rows = self._large_text_import_limit()
        rows = []
        valid_count = bad_count = source_rows = 0
        rng = random.Random(0)
        topology_rows = {}

        def observe_topology(record_index, tokens):
            if points_per_line is None or points_per_line <= 0 or tokens is None:
                return
            row_no, raw_col = divmod(int(record_index), int(points_per_line))
            state = topology_rows.setdefault(row_no, {
                'first': None, 'last': None, 'sum_x': 0.0, 'sum_y': 0.0,
                'count': 0, 'steps': [], 'previous': None,
            })
            x = float(tokens[x_idx]); y = float(tokens[y_idx])
            point = (raw_col, x, y)
            if state['first'] is None or raw_col < state['first'][0]:
                state['first'] = point
            if state['last'] is None or raw_col > state['last'][0]:
                state['last'] = point
            if state['previous'] is not None and raw_col == state['previous'][0] + 1:
                step = float(np.hypot(x - state['previous'][1], y - state['previous'][2]))
                if np.isfinite(step) and step > 0:
                    state['steps'].append(step)
            state['previous'] = point
            state['sum_x'] += x; state['sum_y'] += y; state['count'] += 1

        if sampled and method == 'spatial_grid':
            x_min = y_min = np.inf
            x_max = y_max = -np.inf
            for record_index, _, tokens in iter_records():
                source_rows += 1
                if tokens is None:
                    bad_count += 1
                    continue
                valid_count += 1
                observe_topology(record_index, tokens)
                x = float(tokens[x_idx]); y = float(tokens[y_idx])
                x_min = min(x_min, x); x_max = max(x_max, x)
                y_min = min(y_min, y); y_max = max(y_max, y)
            if valid_count < 3:
                raise ValueError("Precitec有效 X/Y/Thickness 记录少于3条。")
            max_safe_side = self._max_safe_grid_side(max_rows)
            requested = int(getattr(self, 'large_text_grid_count', 0))
            grid_side = min(requested if requested > 0 else self._auto_spatial_grid_side(valid_count, max_rows),
                            max_safe_side)
            x_span = x_max - x_min; y_span = y_max - y_min
            cells = {}
            for record_index, line_no, tokens in iter_records():
                if tokens is None: continue
                x = float(tokens[x_idx]); y = float(tokens[y_idx]); z = float(tokens[z_idx])
                ix = 0 if x_span <= 0 else min(max(int((x - x_min) / x_span * grid_side), 0), grid_side - 1)
                iy = 0 if y_span <= 0 else min(max(int((y - y_min) / y_span * grid_side), 0), grid_side - 1)
                key = iy * grid_side + ix
                item = (record_index, line_no, tokens)
                state = cells.get(key)
                if state is None:
                    cells[key] = {'first': item, 'min': item, 'max': item}
                else:
                    if z < float(state['min'][2][z_idx]): state['min'] = item
                    if z > float(state['max'][2][z_idx]): state['max'] = item
            for key in sorted(cells):
                unique = {}
                for item in (cells[key]['first'], cells[key]['min'], cells[key]['max']):
                    unique[item[0]] = item
                rows.extend(unique.values())
        else:
            for record_index, line_no, tokens in iter_records():
                source_rows += 1
                if tokens is None:
                    bad_count += 1
                    continue
                valid_count += 1
                observe_topology(record_index, tokens)
                item = (record_index, line_no, tokens)
                if not sampled:
                    rows.append(item)
                else:
                    self._reservoir_add(rows, item, valid_count, max_rows, rng)

        if valid_count < 3:
            raise ValueError("Precitec有效 X/Y/Thickness 记录少于3条。")
        rows.sort(key=lambda item: item[0])
        frame = pd.DataFrame([item[2] for item in rows], columns=columns)

        topology_valid = False
        topology_reason = ''
        serpentine_rows = set()
        local_steps = []
        line_centers = []
        reference_vector = None
        if points_per_line and number_of_lines and topology_rows:
            for row_no in sorted(topology_rows):
                state = topology_rows[row_no]
                first, last = state['first'], state['last']
                if first is not None and last is not None and last[0] > first[0]:
                    vector = np.array([last[1] - first[1], last[2] - first[2]], dtype=float)
                    if np.linalg.norm(vector) > 0 and reference_vector is None:
                        reference_vector = vector
                    if reference_vector is not None and np.dot(vector, reference_vector) < 0:
                        serpentine_rows.add(int(row_no))
                local_steps.extend(state['steps'])
                if state['count']:
                    line_centers.append((row_no, state['sum_x'] / state['count'], state['sum_y'] / state['count']))
            reasons = []
            if source_rows != expected_points:
                reasons.append('记录数与表头尺寸不一致')
            if max(topology_rows) >= number_of_lines:
                reasons.append('记录行号超出 NumberOfLines')
            if reference_vector is None:
                reasons.append('无法识别扫描线方向')
            steps = np.asarray(local_steps, dtype=float)
            if steps.size:
                median_step = float(np.median(steps))
                p95_step = float(np.percentile(steps, 95))
                if median_step <= 0 or p95_step > median_step * 12.0:
                    reasons.append('行内连续性异常')
            else:
                median_step = 0.0
                reasons.append('缺少连续行内点')
            if len(line_centers) >= 2:
                centers = np.asarray([[item[1], item[2]] for item in line_centers], dtype=float)
                center_steps = np.linalg.norm(np.diff(centers, axis=0), axis=1)
                center_steps = center_steps[np.isfinite(center_steps) & (center_steps > 0)]
                if center_steps.size == 0:
                    reasons.append('扫描线之间没有物理分离')
            else:
                reasons.append('有效扫描线不足2条')
            topology_valid = not reasons
            topology_reason = '验证通过' if topology_valid else '；'.join(reasons)
            matrix_rows = []
            matrix_cols = []
            topology_rows_out = []
            topology_cols_out = []
            for record_index, _, _ in rows:
                row_no, raw_col = divmod(int(record_index), int(points_per_line))
                col_no = points_per_line - 1 - raw_col if row_no in serpentine_rows else raw_col
                matrix_rows.append(row_no)
                matrix_cols.append(col_no)
                topology_rows_out.append(row_no)
                topology_cols_out.append(col_no)
            frame['_matrix_row'] = matrix_rows
            frame['_matrix_col'] = matrix_cols
            if topology_valid and not sampled:
                frame['_topology_row'] = topology_rows_out
                frame['_topology_col'] = topology_cols_out
        else:
            median_step = 0.0
            topology_reason = '缺少 PointsPerLine/NumberOfLines，回退普通点云拓扑'
        incomplete = expected_points is not None and source_rows != expected_points
        completeness_warning = ''
        if incomplete:
            completeness_warning = f"预期 {expected_points:,} 条，实际数据记录 {source_rows:,} 条"
        strategy = 'Precitec FSS全量读取'
        sample_key = 'full'; extrema = True
        if sampled and method == 'file_position':
            strategy = 'Precitec FSS文件位置流式采样'; sample_key = 'file_position'; extrema = False
        elif sampled:
            strategy = 'Precitec FSS空间网格流式采样'; sample_key = 'spatial_grid'
        metadata = {f'HeaderLine{i + 1}': value for i, value in enumerate(preamble)}
        if points_per_line is not None: metadata['PointsPerLine'] = points_per_line
        if number_of_lines is not None: metadata['NumberOfLines'] = number_of_lines
        notes = [f"Precitec FSS", f"有效 {valid_count:,}", f"坏行 {bad_count:,}"]
        if expected_points is not None:
            notes.append(f"预期/实际 {expected_points:,}/{source_rows:,}")
        if incomplete: notes.append('完整性警告')
        self.import_info.update({
            'strategy': strategy,
            'source_format': 'Precitec FSS Explorer SCAN PATH DATA',
            'sampled': sampled,
            'sample_method_key': sample_key,
            'extrema_preserved': extrema,
            'import_rows': len(frame),
            'source_valid_rows': valid_count,
            'source_record_rows': source_rows,
            'valid_rows': valid_count,
            'missing_points': 0,
            'bad_rows': bad_count,
            'expected_points': expected_points,
            'points_per_line': points_per_line,
            'number_of_lines': number_of_lines,
            'completeness_warning': completeness_warning,
            'mapping_x_col': columns[x_idx],
            'mapping_y_col': columns[y_idx],
            'mapping_z_col': columns[z_idx],
            'z_source_field': columns[z_idx],
            'z_source_unit': 'µm',
            'sampling_pitch_source': '不适用（物理坐标列）',
            'precitec_topology_valid': bool(topology_valid),
            'precitec_topology_usable': bool(topology_valid and not sampled),
            'precitec_topology_reason': topology_reason,
            'precitec_serpentine_rows': len(serpentine_rows),
            'precitec_local_spacing_mm': float(median_step),
            'topology_method': ('matrix8' if topology_valid and not sampled
                                else 'Delaunay/adaptive kNN'),
            'header_source_line': int(header_line_no),
            'header_confidence': 'semantic',
            'header_source': 'precitec',
            'header_auto_mapping': {'x': x_idx, 'y': y_idx, 'z': z_idx},
            'header_unit_hints': {'x': 'mm', 'y': 'mm', 'z': 'µm'},
            'metadata': metadata,
            'notes': ' | '.join(notes),
        })
        notes.append(f"拓扑: {topology_reason}")
        self.import_info['notes'] = ' | '.join(notes)
        self.last_import_note = '；'.join(notes)
        if completeness_warning:
            self.last_import_note += f"。完整性警告：{completeness_warning}。"
        return frame
