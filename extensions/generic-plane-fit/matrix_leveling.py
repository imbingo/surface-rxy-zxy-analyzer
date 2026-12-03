"""Full-resolution height-matrix leveling for the optional fitting extension."""

from dataclasses import dataclass, field
from html import escape
from pathlib import Path
import csv
import json
import math
import time

import numpy as np

from surface_analyzer.mixins.data_io import DataIOMixin
from surface_analyzer.workers import TaskCancelled


PREVIEW_LIMIT = 4096
BLOCK_POINTS = 32_768
IDLE_TIMEOUT = 30


@dataclass
class PlaneMoments:
    count: int = 0
    center: np.ndarray = field(default_factory=lambda: np.zeros(3))
    scatter: np.ndarray = field(default_factory=lambda: np.zeros((3, 3)))

    def add(self, points):
        if not len(points):
            return
        center = points.mean(axis=0)
        centered = points - center
        total = self.count + len(points)
        delta = center - self.center
        self.scatter += centered.T @ centered + np.outer(delta, delta) * (self.count * len(points) / total)
        self.center += delta * (len(points) / total)
        self.count = total

    def fit(self, label):
        if self.count < 3:
            raise ValueError(f'{label}拟合至少需要 3 个有效点。')
        eigenvalues, axes = np.linalg.eigh(self.scatter)
        spans = np.sqrt(np.maximum(eigenvalues, 0))
        if spans[2] == 0 or spans[1] <= spans[2] * 1e-6 or spans[0] >= spans[1] * .98:
            raise ValueError(f'{label}测点近共线或无法稳定确定平面法向。')
        normal = axes[:, 0]
        if normal[2] < 0:
            normal = -normal
        return normal, spans[0] / math.sqrt(self.count)


class MatrixSource(DataIOMixin):
    """Use the application text-matrix rules with no DataFrame or display state."""

    def __init__(self, spec, progress):
        self.path = Path(spec['path'])
        if self.path.suffix.lower() not in self.TEXT_SUFFIXES:
            raise ValueError('全量调平支持文本高度矩阵（CSV、TXT、TSV、DAT、ASC、XYZ）。')
        self.stamp = self.stat()
        self.spec = spec
        self.height_matrix_cols = spec['cols']
        self.height_matrix_rows = spec['rows']
        self.import_search_start_row = spec['start_row']
        self.height_matrix_z_unit = 'µm'
        self.meta = None
        errors = []
        for encoding in self._encoding_candidates():
            try:
                meta = self._scan_height_matrix_metadata(self.path, encoding, progress=progress)
                if self.height_matrix_cols:
                    if meta['expected_cols'] not in (None, self.height_matrix_cols):
                        raise ValueError('手动列数与文件头声明不符。')
                    meta['expected_cols'] = self.height_matrix_cols
                layout = self._detect_text_layout(
                    self.path, encoding, start_line_no=self._configured_start_line('height_matrix'),
                    layout_mode='height_matrix', matrix_metadata=meta, progress=progress)
                if layout is None:
                    continue
                layout['matrix_metadata'] = meta
                if not self._looks_like_height_matrix_layout(self.path, encoding, layout, progress=progress):
                    continue
                self.meta, self.layout, self.encoding = meta, layout, encoding
                break
            except UnicodeError as exc:
                errors.append(str(exc))
        if self.meta is None:
            raise ValueError(f'{self.path.name} 未识别到稳定的文本高度矩阵。请核对正文起始行、列数和文件格式。'
                             + (f' 编码诊断：{errors[0]}' if errors else ''))
        cols = self.layout['ncols']
        if self.meta['expected_cols'] not in (None, cols):
            raise ValueError(f'{self.path.name} 矩阵列数与声明不符。')
        if spec['rows'] and self.meta['expected_rows'] not in (None, spec['rows']):
            raise ValueError(f'{self.path.name} 手动行数与文件头声明不符。')
        self.expected_rows = spec['rows'] or self.meta['expected_rows']
        self.layout['expected_rows_hard'] = self.expected_rows
        if not self.expected_rows:
            # A short valid prefix must not conceal a malformed later record.
            self.layout['data_end_line_no'] = None
        fields = set(self.meta['detected_fields'])
        pitch = []
        for axis, manual in zip('xy', spec['pitch_um']):
            if not manual and 'XY校准' not in fields and f'Pitch {axis.upper()}' not in fields:
                raise ValueError(f'{self.path.name} 缺少 {axis.upper()} 步距，请填写该文件的实际步距。')
            pitch.append(manual or self.meta[f'pitch_{axis}_um'])
        if not np.isfinite(pitch).all() or min(pitch) <= 0:
            raise ValueError('矩阵步距必须为正数。')
        self.pitch_mm = np.asarray(pitch) / 1000
        self.z_unit = spec['z_unit'] or (self.meta['z_unit'] if 'Z单位' in fields else None)
        if self.z_unit not in ('mm', 'µm'):
            raise ValueError(f'{self.path.name} 缺少 Z 单位，请选择 mm 或 µm。')
        self.z_scale = 1. if self.z_unit == 'mm' else .001
        self.invalid_values = spec.get('invalid_values') or self.meta['invalid_values']
        self.origin = np.asarray(spec['origin_mm'], dtype=float)
        self.y_sign = spec['y_sign']
        self.roi = spec['roi_mm']
        self.rows = 0
        self.valid = 0
        self.selected = 0

    @staticmethod
    def _mask_matrix_missing_values(values, invalid_values=()):
        if invalid_values:
            return DataIOMixin._mask_matrix_missing_values(values, invalid_values)
        # An unmarked numeric value may be a real extremum on a height map.
        return values

    def stat(self):
        info = self.path.stat()
        return (info.st_size, info.st_mtime_ns, info.st_dev, info.st_ino)

    def blocks(self, progress):
        self.rows = self.valid = self.selected = 0
        columns = np.arange(self.layout['ncols'])
        x_values = self.origin[0] + columns * self.pitch_mm[0]
        x_allowed = np.ones(len(columns), dtype=bool)
        if self.roi:
            xmin, xmax, _, _ = self.roi
            x_allowed = (x_values >= xmin) & (x_values <= xmax)
        parts = []
        points_in_parts = 0
        last_notice = 0.
        for row, (_, values) in enumerate(self._iter_height_matrix_rows(
                self.path, self.encoding, self.layout, self.invalid_values)):
            self.rows = row + 1
            if self.expected_rows and self.rows > self.expected_rows:
                raise ValueError(f'{self.path.name} 超出声明的 {self.expected_rows:,} 行。')
            finite = np.isfinite(values)
            self.valid += int(finite.sum())
            y = self.origin[1] + self.y_sign * row * self.pitch_mm[1]
            if not self.roi or self.roi[2] <= y <= self.roi[3]:
                indices = np.flatnonzero(finite & x_allowed)
                if len(indices):
                    z = self.origin[2] + values[indices] * self.z_scale
                    parts.append(np.column_stack((x_values[indices], np.full(len(indices), y), z,
                                                  np.full(len(indices), row), indices)))
                    points_in_parts += len(indices)
                    self.selected += len(indices)
            now = time.monotonic()
            if now - last_notice >= .4:
                progress(self.rows, self.selected, self.expected_rows)
                last_notice = now
            if points_in_parts >= BLOCK_POINTS:
                yield np.concatenate(parts)
                parts.clear()
                points_in_parts = 0
        if self.expected_rows and self.rows != self.expected_rows:
            raise ValueError(f'{self.path.name} 行数为 {self.rows:,}，预期 {self.expected_rows:,}。')
        if not self.selected:
            raise ValueError(f'{self.path.name} 的分析范围内没有有效点。')
        if parts:
            yield np.concatenate(parts)
        if self.stat() != self.stamp:
            raise ValueError(f'{self.path.name} 在计算时发生变化，请等待写入完成后重试。')
        progress(self.rows, self.selected, self.expected_rows)

    def provenance(self):
        return dict(path=str(self.path), size_bytes=self.stamp[0], mtime_ns=self.stamp[1],
                    rows=self.rows, columns=self.layout['ncols'],
                    body_start_physical_line=self.layout['data_line_no'] + 1,
                    encoding=self.encoding, valid_points=self.valid, included_points=self.selected,
                    pitch_mm=self.pitch_mm.tolist(), first_point_mm=self.origin.tolist(),
                    row_y_direction=self.y_sign, height_unit=self.z_unit,
                    roi_mm=self.roi, invalid_values=self.invalid_values)


def _stage_progress(report, name, start, end):
    def report_rows(rows, selected, expected):
        fraction = min(1., rows / expected) if expected else rows / (rows + 512)
        total = f' / {expected:,}' if expected else ''
        report(start + int((end - start) * fraction),
               f'{name} · 已读 {rows:,}{total} 行 · 已纳入 {selected:,} 点')
    return report_rows


def _extreme(record):
    return dict(xyz_mm=record[:3].tolist(), matrix_row=int(record[3]) + 1,
                matrix_column=int(record[4]) + 1)


def summary_lines(result):
    lines = []
    for key, label in (('maximum', '最高点'), ('minimum', '最低点')):
        point = result[key]
        x, y, z = point['xyz_mm']
        lines.append(f'{label}  X′ {x:.9g} mm   Y′ {y:.9g} mm   Z′ {z * 1000:.9g} µm'
                     f'   （B 第 {point["matrix_row"]:,} 行，第 {point["matrix_column"]:,} 列）')
    lines.append(f'峰谷差 {result["peak_to_valley_um"]:.9g} µm')
    lines.append(f'Rx {result["rx_urad"]:.9g} µrad   Ry {result["ry_urad"]:.9g} µrad')
    if result["A"] is None:
        lines.append(f'B 转换及拟合 {result["B"]["included_points"]:,} 点')
    else:
        lines.append(f'A 拟合 {result["A"]["included_points"]:,} 点   B 转换及拟合 {result["B"]["included_points"]:,} 点')
    return lines


def _write_report(output, result):
    def pretty(value):
        return escape(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False))

    summary = ''.join(f'<li>{escape(line)}</li>' for line in summary_lines(result))
    provenance = ''.join(f'<h2>矩阵 {key}</h2><pre>{pretty(result[key])}</pre>' for key in ('A', 'B') if result[key])
    rms_a = f"A {result['a_rms_um']:.9g} µm，" if result['A'] else ''
    frame = pretty(result['frame'])
    (output / '调平报告.html').write_text(f"""<!doctype html>
<html lang="zh-CN"><meta charset="utf-8"><title>测量面坐标转换报告</title>
<style>body{{font:16px/1.55 system-ui,sans-serif;color:#182838;max-width:920px;margin:36px auto;padding:0 20px}}
h1,h2{{color:#15395b}}li{{margin:.45em 0}}pre{{background:#eff4f8;padding:14px;overflow-wrap:anywhere;white-space:pre-wrap}}
@media print{{body{{margin:0}}pre{{break-inside:avoid}}}}</style>
<h1>测量面坐标转换报告</h1><ul>{summary}</ul>
<p>全量有效测点参与拟合和极值统计。Z′ 为相对所选原点沿 Z′ 轴的有符号高度。
Rx/Ry 是 B 的正交拟合法向在所选坐标系中的投影倾角，峰谷差为最高 Z′ 减最低 Z′。
矩阵行列号从 1 开始。CSV 中坐标使用 mm。</p>
<p>拟合 RMS · {rms_a}B {result['b_rms_um']:.9g} µm</p>
<h2>基准坐标系</h2><pre>{frame}</pre>{provenance}
<p><a href="转换测点.csv">全量转换测点 CSV</a></p></html>
""", encoding='utf-8')


def execute_leveling(job, output, report):
    mode = job.get('coordinate_mode', 'base')
    axis = job['axis']
    machine = mode == 'source'
    base = a_rms = None
    if mode == 'alignment':
        basis = np.asarray(job['basis'], dtype=float)
        origin = np.asarray(job['origin_point'], dtype=float)
        if (basis.shape != (3, 3) or origin.shape != (3,) or not np.isfinite(origin).all()
                or not np.allclose(basis @ basis.T, np.eye(3)) or np.linalg.det(basis) <= 0):
            raise ValueError('基准轴或原点无效。')
    else:
        report(2, 'A · 识别编码、矩阵尺寸、步距及高度单位')
        base = MatrixSource(job['A'], lambda _, message: report(3, f'A · {message}'))
        a_fit = PlaneMoments()
        report(6, 'A · 读取完整矩阵并累计正交拟合')
        for points in base.blocks(_stage_progress(report, 'A · 全量正交拟合', 6, 34)):
            a_fit.add(points[:, :3])
        report(36, 'A · 求解拟合法向并建立调平坐标系')
        normal, a_rms = a_fit.fit('基准面 A')
        if mode == 'feature_plane':
            if base.stat() != base.stamp:
                raise ValueError('拟合期间源文件发生变化。')
            low, high = np.inf, -np.inf
            z_low, z_high = np.inf, -np.inf
            for points in base.blocks(_stage_progress(report, 'A · 全量法向残差极值', 40, 95)):
                distances = (points[:, :3]-a_fit.center) @ normal
                low, high = min(low, float(distances.min())), max(high, float(distances.max()))
                z_low, z_high = min(z_low, float(points[:, 2].min())), max(z_high, float(points[:, 2].max()))
            eigenvalues = np.maximum(np.linalg.eigvalsh(a_fit.scatter), 0)
            warnings = []
            if eigenvalues[1] < eigenvalues[2]*1e-6:
                warnings.append('测点在第二方向分布较窄，法向对噪声敏感。')
            if eigenvalues[0] > eigenvalues[1]*.04:
                warnings.append('法向散布较大，请检查选区是否包含多个面。')
            quality = dict(rms_mm=a_rms, pv_mm=high-low, minimum_mm=low, maximum_mm=high,
                           input_count=a_fit.count, retained_count=a_fit.count, rejected_count=0,
                           definition='到拟合平面的有符号法向距离', warnings=warnings)
            result = dict(status='success', point=a_fit.center.tolist(), normal=normal.tolist(),
                          count=a_fit.count, rms_mm=a_rms, quality=quality,
                          z_min_mm=z_low, z_max_mm=z_high, source=base.provenance())
            (output / 'run.json').write_text(json.dumps(result, allow_nan=False), encoding='utf-8')
            report(100, '全量基准面拟合完成')
            return
        origin = np.zeros(3) if machine else a_fit.center
        if job.get('origin_rule') == 'centroid':
            origin = a_fit.center
        elif job.get('origin_point') is not None:
            origin = np.array(job['origin_point'], dtype=float)
        if machine:
            basis = np.eye(3)
        else:
            reference = np.eye(3)[axis]
            projected = reference - (reference @ normal) * normal
            length = np.linalg.norm(projected)
            if length < 1e-3:
                raise ValueError('所选参考轴近似垂直于 A 面，请选择另一个面内参考轴。')
            x_axis = projected / length
            basis = np.stack((x_axis, np.cross(normal, x_axis), normal))
    report(40, 'B · 识别编码、矩阵尺寸、步距及高度单位')
    measure = MatrixSource(job['B'], lambda _, message: report(41, f'B · {message}'))
    b_fit = PlaneMoments()
    minimum = maximum = None
    preview = np.empty((0, 5))
    sample_keys = np.empty(0)
    sample_rng = np.random.default_rng(0)
    report(44, 'B · 开始逐块转换、搜索极值及写出 CSV')
    with (output / '转换测点.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        csv.writer(stream).writerow(('X_prime_mm', 'Y_prime_mm', 'Z_prime_mm', 'matrix_row', 'matrix_column'))
        for points in measure.blocks(_stage_progress(report, 'B · 全量转换并写出 CSV', 44, 90)):
            points[:, :3] = (points[:, :3] - origin) @ basis.T
            b_fit.add(points[:, :3])
            low = points[points[:, 2].argmin()]
            high = points[points[:, 2].argmax()]
            if minimum is None or low[2] < minimum[2]:
                minimum = low.copy()
            if maximum is None or high[2] > maximum[2]:
                maximum = high.copy()
            keys = np.concatenate((sample_keys, sample_rng.random(len(points))))
            preview_candidates = np.vstack((preview, points))
            cap = PREVIEW_LIMIT - 2
            if len(keys) > cap:
                take = np.argpartition(keys, cap - 1)[:cap]
                sample_keys, preview = keys[take], preview_candidates[take]
            else:
                sample_keys, preview = keys, preview_candidates
            points[:, 3:] += 1
            np.savetxt(stream, points, delimiter=',', fmt=('%.17g', '%.17g', '%.17g', '%d', '%d'))
    report(92, 'B · 求解全量 Rx/Ry 并核对原文件')
    measure_normal, b_rms = b_fit.fit('测量面 B')
    if abs(measure_normal[2]) < 1e-12:
        raise ValueError('待测面拟合结果近乎垂直于基准面，无法给出可靠的高度面 Rx/Ry。')
    rx = math.atan2(-measure_normal[1], measure_normal[2])
    ry = math.atan2(measure_normal[0], measure_normal[2])
    if (base and base.stat() != base.stamp) or measure.stat() != measure.stamp:
        raise ValueError('扫描文件在计算期间发生变化，请等待写入完成后重试。')
    result = dict(status='success', schema_version=1, A=base.provenance() if base else None, B=measure.provenance(),
                  minimum=_extreme(minimum), maximum=_extreme(maximum),
                  peak_to_valley_um=float((maximum[2] - minimum[2]) * 1000),
                  rx_urad=rx * 1e6, ry_urad=ry * 1e6, rx_deg=math.degrees(rx), ry_deg=math.degrees(ry),
                  a_rms_um=a_rms * 1000 if base else None, b_rms_um=b_rms * 1000,
                  frame=dict(origin_rule=job.get('origin_rule','default'), coordinate_mode=mode, alignment_features=job.get('alignment_features'), origin_mm=origin.tolist(), axes_in_machine=basis.tolist(),
                             x_reference_axis=None if mode == 'alignment' else 'XYZ'[axis], B_normal_in_frame=measure_normal.tolist()))
    report(96, '正在生成全量结果报告及主控预览')
    preview = np.unique(np.vstack((preview, minimum, maximum)), axis=0)
    np.save(output / 'preview.npy', preview[:, :3], allow_pickle=False)
    _write_report(output, result)
    (output / '调平指标.json').write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False),
                                        encoding='utf-8')
    (output / 'run.json').write_text(json.dumps(result, ensure_ascii=False, allow_nan=False), encoding='utf-8')
    report(100, '全量转换及报告生成完成')


def run_leveling(job, output, progress, cancelled):
    """Run in the extension's existing cancellable background task."""
    def report(percent, message):
        if cancelled.is_set():
            raise TaskCancelled()
        progress(percent, message)

    execute_leveling(job, output, report)
    return json.loads((output / 'run.json').read_text(encoding='utf-8'))

