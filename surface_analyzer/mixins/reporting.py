"""ReportingMixin extracted from the V3.9.3 application."""
from ..pose_operations import pipeline_text as pose_pipeline_text

import sys
import os
import re
import mmap
import json
import tempfile
import copy
from collections import deque
from pathlib import Path
from datetime import datetime

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.patches import FancyBboxPatch, Rectangle as MplRectangle, Circle as MplCircle
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.backends.backend_agg import FigureCanvasAgg
from ..judgment import judgment_summary
from ..display_metrics import metric_metadata
from matplotlib.widgets import RectangleSelector
from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QPushButton,
    QFileDialog, QLabel, QSplitter, QGroupBox, QGridLayout, QMessageBox,
    QScrollArea, QComboBox, QTabWidget, QDoubleSpinBox, QSpinBox, QCheckBox,
    QDialog, QDialogButtonBox, QFrame, QSizePolicy, QGraphicsDropShadowEffect,
    QStackedWidget, QSizeGrip,
)
from PyQt6.QtCore import Qt, QPoint, QPointF, QEvent
from PyQt6.QtGui import QColor, QPixmap, QPainter, QPen
from ..dialog_paths import dialog_initial_path, remember_dialog_path, compact_report_stem
from ..format_extensions import FormatRegistry
from scipy.spatial import cKDTree

from ..plotting import set_surface_box_aspect, set_xy_equal_aspect
from ..polynomial import fit_polynomial_surface, evaluate_polynomial_surface



class ReportingMixin:
    EXPORT_ORIGIN_SETTINGS_KEY = 'export/zero_origin_active_points'

    def _export_origin_zero_active_points_enabled(self):
        return bool(self.settings.value(
            self.EXPORT_ORIGIN_SETTINGS_KEY, False, type=bool))

    def _set_export_origin_zero_active_points(self, enabled):
        self.settings.setValue(self.EXPORT_ORIGIN_SETTINGS_KEY, bool(enabled))

    def _export_origin_offset(self, fx, fy, *, use_current_scan=True):
        if not self._export_origin_zero_active_points_enabled() or len(fx) == 0:
            return 0.0, 0.0
        # Use the complete scan before ROI, manual deletion and filtering.
        if use_current_scan and self.df_raw is not None:
            fx, fy, fz = self.get_final_transformed_data(self.df_raw)
            valid = np.isfinite(fx) & np.isfinite(fy) & np.isfinite(fz)
            fx, fy = fx[valid], fy[valid]
        if len(fx) == 0:
            return 0.0, 0.0
        return float(np.min(fx) / 2 + np.max(fx) / 2), float(np.min(fy) / 2 + np.max(fy) / 2)

    @staticmethod
    def _translated_roi_shapes_for_xy(roi_shapes, dx, dy):
        translated_shapes = []
        for shape in roi_shapes or []:
            translated = dict(shape)
            if translated.get('type') == 'smart_face':
                translated['seed_x'] = float(translated.get('seed_x', 0.0)) - dx
                translated['seed_y'] = float(translated.get('seed_y', 0.0)) - dy
            else:
                translated['cx'] = float(translated.get('cx', 0.0)) - dx
                translated['cy'] = float(translated.get('cy', 0.0)) - dy
            translated_shapes.append(translated)
        return translated_shapes

    def _current_result_exportable(self):
        if self.import_info.get('gap_result_stale', False):
            QMessageBox.warning(self, "胶厚结果已失效", "配准已变化，请重新计算胶厚后再导出主控结果。")
            return False
        if self.last_metrics is None:
            QMessageBox.warning(self, "分析结果无效", "请先完成有效的二维面型分析后再导出。")
            return False
        return True

    @staticmethod
    def _import_trace_text(import_info):
        info = import_info or {}
        derived_trace = [f"派生列: {d['name']} = {d['expression']} [{d['unit']}]"
                         for d in info.get('derived_columns', [])]
        source_format = str(info.get('source_format') or '--')
        from ..data_scale import source_counts
        valid = source_counts(info)[1].text()
        missing = int(info.get('missing_points', 0) or 0)
        bad = int(info.get('bad_rows', 0) or 0)
        rows = info.get('matrix_rows'); cols = info.get('matrix_cols')
        expected = info.get('expected_points')
        topology = ''
        if rows is not None and cols is not None:
            topology = f" | 网格 {int(rows)}×{int(cols)}"
        elif expected is not None:
            topology = (f" | 预期/实际 {int(expected):,}/"
                        f"{int(info.get('source_record_rows', 0) or 0):,}")
        lines = [f"识别格式: {source_format}",
                 f"源数据统计: 有效 {valid} | 缺测 {missing:,} | 坏行 {bad:,}{topology}"]
        lines.extend(derived_trace)
        if info.get('memory_result'):
            lines.append('内存结果编辑副本；源计算结果保持不变，不可直接保存为文件型组合槽。')
            from .parallelism import ParallelismMixin
            short_text = ParallelismMixin._short_report_text
            provenance = info.get('memory_provenance', {})
            inputs = provenance.get('inputs', {})
            names = [short_text(Path(str(v.get('name', '--'))).name, 35) for v in inputs.values() if isinstance(v,dict)]
            errors = provenance.get('errors', [])
            error_text = short_text('; '.join(str(e.get('message','')) for e in errors[:2]), 80)
            lines.append(str(provenance.get('result_type', 'VIG')) + ' 来源: ' + ' / '.join(names[:2]) + f"；失败 {provenance.get('n_errors',0)} 点 {error_text}；完整追溯见 CSV")
            if provenance.get('result_type') == '膜厚':
                lines.append(f"膜厚匹配：{provenance.get('original_points', 0):,} 点；容差 {provenance.get('tolerance', 0):.6g} mm")
                for role, record in inputs.items():
                    if role != 'stack' and record is not None:
                        lines.append(f"配准 {role}：ΔX {record.get('offset_x',0):+.6g} / ΔY {record.get('offset_y',0):+.6g} mm")
                for line in provenance.get('reports', []):
                    lines.append('匹配信息：' + short_text(line, 85))
            lines.append(str(provenance.get('result_type', 'VIG')) + ' 追溯: ' + json.dumps(provenance, ensure_ascii=False))
        if info.get('format_extension_id'):
            lines.append(f"格式扩展: {info['format_extension_id']} "
                         f"v{info.get('format_extension_version')} | "
                         f"Layer: {info.get('format_extension_layer', '')}")
            if info.get('notes'):
                lines.append(str(info['notes']))
        header_confidence = str(info.get('header_confidence') or '')
        if header_confidence:
            header_label = {'semantic': 'semantic', 'candidate': 'candidate',
                            'generated': 'generated'}.get(header_confidence, header_confidence)
            header_line = info.get('header_source_line')
            mapping = info.get('auto_mapping_result') or info.get('header_auto_mapping') or {}
            header_text = f"表头: {header_label}"
            if header_line:
                header_text += f" | 来源行 {int(header_line)}"
            if mapping:
                header_text += f" | 自动映射 {mapping}"
            lines.append(header_text)
        if info.get('sampling_downgraded'):
            lines.append(f"采样降级: {info.get('sampling_downgrade_reason', '列语义不确定')}")
        from ..matrix_sampling import pixel_pitch_summary
        coordinate_parts = []
        pitch_text = pixel_pitch_summary(info)
        if pitch_text:
            coordinate_parts.append(pitch_text)
        camera = info.get('detected_camera_res_um')
        if camera is not None:
            coordinate_parts.append(f"CameraRes检测值 {float(camera):g} µm/点")
        if coordinate_parts:
            lines.append(" | ".join(coordinate_parts))
        z_field = str(info.get('z_source_field') or '')
        z_unit = str(info.get('z_source_unit') or '')
        warning = str(info.get('completeness_warning') or '')
        if z_field:
            semantics = '（厚度分布）' if z_field.casefold() == 'thickness 1' else ''
            z_line = f"Z来源: {z_field} | 原单位: {z_unit}{semantics}"
            if warning:
                z_line += f" | 完整性警告: {warning}"
            lines.append(z_line)
        elif warning:
            lines.append(f"完整性警告: {warning}")
        topology_reason = str(info.get('precitec_topology_reason') or '')
        if topology_reason:
            lines.append(
                f"Precitec拓扑: {'矩阵8邻域' if info.get('precitec_topology_usable') else '自适应点云回退'}"
                f" | {topology_reason} | 局部点距 {float(info.get('precitec_local_spacing_mm', 0.0) or 0.0):.6g} mm")
        sigma = info.get('sigma_clip') or {}
        if sigma:
            sigma_line = (
                f"迭代σ裁剪: 请求 {sigma.get('requested_model')} | 实际 "
                f"{sigma.get('actual_model')} | {sigma.get('sigma_k')}σ | "
                f"迭代 {sigma.get('actual_iterations')}/{sigma.get('max_iterations')} | "
                f"剔除 {int(sigma.get('removed_points', 0)):,}/"
                f"{int(sigma.get('input_points', 0)):,}")
            if sigma.get('fallback_reason'):
                sigma_line += f" | 降阶原因: {sigma['fallback_reason']}"
            lines.append(sigma_line)
        spatial = info.get('spatial_gaussian') or {}
        if spatial:
            from ..spatial_evaluation import FACTOR
            lines.append(
                f"空间高斯低通: σ={float(spatial.get('sigma_mm', 0.0)):.4g} mm | "
                f"等效截止波长={float(spatial.get('sigma_mm', 0.0))/FACTOR:.6g} mm | "
                f"作用半径={float(spatial.get('support_radius_mm', 0.0)):.4g} mm | "
                f"{spatial.get('method', '--')} | 不补孔 | "
                f"Z变化RMS={float(spatial.get('rms_change_um', 0.0)):.3f} µm")
        return lines

    def export_report_image(self):
        if getattr(self,'matrix_panel',None) is not None and self.df_raw is None:
            from ..matrix_panel import NOTICE
            self._show_status(NOTICE,8000)
            return None
        """导出当前测量的报告图（与批量处理同款：主页面全部信息 + 四视图）。
        使用简短默认文件名，完整来源保留在报告内容中。"""
        if not self._current_result_exportable():
            return
        if self.df_raw is None or self.active_idx is None or self.last_metrics is None:
            QMessageBox.warning(self, "暂无数据", "请先载入并解析数据，再导出测量报告图。")
            return
        if not self._confirm_estimated_metrics('导出测量报告图'):
            return
        src = self.current_source_name if self.current_source_name not in (None, '', '--') else 'report'
        if src.startswith('GAP(') or self.import_info.get('source_format')=='膜厚扣减结果':
            prefix='膜厚报告'
        else:
            stem=compact_report_stem(Path(src).stem or 'report')
            prefix='Result_'+stem
        default_name=f"{prefix}_{datetime.now():%Y%m%d_%H%M%S}.png"
        path, _ = QFileDialog.getSaveFileName(
            self, "导出测量报告图", dialog_initial_path('export', default_name),
            "PNG 图片 (*.png);;All Files (*)")
        if not path:
            return
        remember_dialog_path('export', path)
        try:
            fig = self._render_current_single_report()
            fig.savefig(path, dpi=150)
            self.statusBar().showMessage(f"已导出报告图: {path}", 6000)
            QMessageBox.information(self, "导出成功", f"测量报告图已导出：\n{path}")
        except Exception as e:
            QMessageBox.critical(self, "导出失败", str(e))

    def _render_current_single_report(self):
        if getattr(self,'matrix_panel',None) is not None and self.df_raw is None:
            from ..matrix_panel import NOTICE
            raise ValueError(NOTICE)
        self._ensure_all_high_order_models()
        tx, ty, tz = self.get_final_transformed_data(self.df_raw)
        raw_tz = tz
        analysis_z = getattr(self, '_analysis_z_full', None)
        if analysis_z is not None and len(analysis_z) == len(tz):
            tz = np.asarray(analysis_z, dtype=float)
        fx, fy, fz = tx[self.active_idx], ty[self.active_idx], tz[self.active_idx]
        zero_origin_enabled = self._export_origin_zero_active_points_enabled()
        dx, dy = self._export_origin_offset(fx, fy)
        tx_s, ty_s = tx - dx, ty - dy
        metrics = self.compute_plane_metrics(
            tx_s[self.active_idx], ty_s[self.active_idx], fz)
        pipeline_text = pose_pipeline_text(self.transform_pipeline)
        filter_text = self.cb_filter.currentText()
        if self.cb_filter.currentIndex() == 2:
            filter_text += f" (k={self.spin_k.value()}, 阈值={self.spin_thresh.value()}µm)"
        elif self.cb_filter.currentIndex() == 3:
            filter_text += (f" (残差基准={self.cb_sigma_residual.currentText()}, "
                            f"σ={self.spin_sigma.value()}, 迭代上限={self.spin_sigma_iter.value()})")
        elif self.cb_filter.currentIndex() == 4:
            filter_text += f" (空间σ={self.spin_gaussian_sigma.value():.4g} mm, 不补孔)"
        fig = self._render_report_figure(
            self.current_source_name, tx_s, ty_s, tz, self.active_idx, metrics,
            self.n_filtered, pipeline_text, filter_text, self.import_info,
            getattr(self, 'display_surface_mode', 'raw'),
            render_config={'xy_mode': self.canvas.xy_mode.currentData(),
                           'color_scale_mode': self.cb_color_scale.currentData(),
                           'color_scale': self.cb_color_scale.config(),
                           'xy_raster_max_side': 1200},
            roi_info=self._roi_report_info(
                tx, ty, raw_tz, matrix_rc=self._matrix_rc_for_current_data(),
                topology_domain_mask=self.manual_mask),
            overview_idx=np.flatnonzero(self.manual_mask),
            roi_mask_all=(getattr(self, '_effective_roi_mask_cache', None)
                          if self._roi_is_active() else np.ones(len(tz), dtype=bool)),
            xy_offset=(dx, dy) if zero_origin_enabled else None)
        return fig

    def save_file(self):
        from ..matrix_panel import blocked
        if blocked(self):
            return
        if self.df_raw is None or self.active_idx is None: return
        if not self._current_result_exportable():
            return
        if not self._confirm_estimated_metrics('导出CSV'):
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "导出", dialog_initial_path('export', "Result_Data.csv"),
            "CSV (*.csv)")
        if not path: return
        remember_dialog_path('export', path)
        try:
            self._ensure_all_high_order_models()
            tx, ty, tz = self.get_final_transformed_data(self.df_raw)
            raw_tz = tz
            analysis_z = getattr(self, '_analysis_z_full', None)
            if analysis_z is not None and len(analysis_z) == len(tz):
                tz = np.asarray(analysis_z, dtype=float)
            fx, fy, fz = tx[self.active_idx], ty[self.active_idx], tz[self.active_idx]

            df_out = pd.DataFrame({
                'X_mm': fx,
                'Y_mm': fy,
                'Z_um': fz * 1000.0,   # 内部 mm -> 导出 µm 必须乘 1000
            })
            if self.cb_filter.currentIndex() == 4:
                df_out['Z_raw_um'] = raw_tz[self.active_idx] * 1000.0
                df_out['Gaussian_removed_um'] = (
                    raw_tz[self.active_idx] - fz) * 1000.0
            if self.current_coeffs is not None:
                c = self.current_coeffs
                df_out['Resid_um'] = (fz - (c[0] * fx + c[1] * fy + c[2])) * 1000.0
            for order, model in sorted(getattr(self, 'high_order_models', {}).items()):
                df_out[f'Resid_Order{order}_um'] = (
                    fz - evaluate_polynomial_surface(model, fx, fy)) * 1000.0
            zero_origin_enabled = self._export_origin_zero_active_points_enabled()
            dx, dy = self._export_origin_offset(fx, fy)
            df_out['X_mm'] = fx - dx
            df_out['Y_mm'] = fy - dy

            display_values = self._single_display_metrics
            if display_values is None:
                mode = getattr(self,'display_surface_mode','raw')
                display_values = self.last_metrics if mode == 'raw' else {'display_mode':mode,'available':False}
            pipeline_text = pose_pipeline_text(self.transform_pipeline)
            filter_text = self.cb_filter.currentText()
            if self.cb_filter.currentIndex() == 2:
                filter_text += f" (k={self.spin_k.value()}, 局部阈值={self.spin_thresh.value()}µm, 全局兜底阈值={self.spin_thresh.value()}µm)"
            elif self.cb_filter.currentIndex() == 3:
                filter_text += (f" (残差基准={self.cb_sigma_residual.currentText()}, "
                                f"σ={self.spin_sigma.value()}, 迭代上限={self.spin_sigma_iter.value()})")
            elif self.cb_filter.currentIndex() == 4:
                filter_text += f" (空间σ={self.spin_gaussian_sigma.value():.4g} mm, 不补孔)"
            roi_info = self._roi_report_info(
                tx, ty, raw_tz, matrix_rc=self._matrix_rc_for_current_data(),
                topology_domain_mask=self.manual_mask)
            quality = self._current_metric_quality()
            meta = [
                f"# ===== 面型及Rxy分析工具 {self.APP_VERSION} 导出 =====",
                f"# 导出时间: {datetime.now():%Y-%m-%d %H:%M:%S}",
                f"# 数据来源: {self.current_source_name}",
                f"# 变换路径: {pipeline_text}",
                (f"# 导出坐标原点: 有效扫描点集 XY 中心归零（导出 X = 界面 X − {dx:.6f} mm，"
                 f"导出 Y = 界面 Y − {dy:.6f} mm；拟合平面系数和 ROI 形状仍为界面坐标）"
                 if zero_origin_enabled else "# 导出坐标原点: 与界面坐标一致"),
                f"# 滤波模式: {filter_text}",
                f"# ROI: {roi_info['summary']}",
                f"# 滤波剔除点数: {self.n_filtered} | 手动删除点数: {int((~self.manual_mask).sum())} | 导出点数: {len(fz)}",
                f"# 手动删除重放: {self._manual_deletion_summary()}",
                f"# 当前显示模式: {getattr(self, 'display_surface_mode', 'raw')}",
                *[f"# {key}={value}" for key,value in metric_metadata(
                    self._single_metric_config(),getattr(self,'display_surface_mode','raw')).items()],
                f"# 输入布局: {self.import_info.get('input_layout_mode', 'point_table')}",
                f"# 导入方式: {self.import_info.get('strategy', '--')} | 是否抽样: {self.import_info.get('sampled', False)}",
                f"# 结果质量: {quality['label']}",
                f"# 源文件大小: {self.import_info.get('file_size_mb', 0.0):.1f} MB | 读入行数: {self.import_info.get('import_rows', 0)} | 有效点数: {self.import_info.get('valid_rows', len(self.df_raw) if self.df_raw is not None else 0)}",
                f"# 显示上限: {self._display_limit()} 点 | 最近一次绘图显示: {self.last_displayed_points} 点",
            ]
            sigma_summary = getattr(self, 'last_sigma_summary', None)
            if sigma_summary:
                meta.extend([
                    f"# Sigma residual model: {sigma_summary['actual_model']}",
                    f"# Sigma requested model: {sigma_summary['requested_model']}",
                    f"# Sigma threshold: {sigma_summary['sigma_k']}",
                    f"# Sigma max iterations: {sigma_summary['max_iterations']}",
                    f"# Sigma actual iterations: {sigma_summary['actual_iterations']}",
                    f"# Sigma removed points: {sigma_summary['removed_points']}",
                ])
                if sigma_summary.get('fallback_reason'):
                    meta.append(f"# Sigma fallback reason: {sigma_summary['fallback_reason']}")
            spatial_summary = getattr(self, 'last_spatial_filter_summary', None)
            if spatial_summary:
                meta.extend([
                    f"# Spatial Gaussian sigma mm: {spatial_summary['sigma_mm']}",
                    f"# Spatial Gaussian support radius mm: {spatial_summary['support_radius_mm']}",
                    f"# Spatial Gaussian method: {spatial_summary['method']}",
                    "# Spatial Gaussian hole filling: disabled",
                    f"# Spatial Gaussian removed RMS um: {spatial_summary['rms_change_um']}",
                ])
            display_mode = str(getattr(self, 'display_surface_mode', 'raw'))
            if display_mode != 'raw':
                try:
                    display_order = int(display_mode.rsplit('_', 1)[1])
                except (ValueError, IndexError):
                    display_order = 1
                display_model = getattr(self, 'high_order_models', {}).get(display_order)
                if display_model is not None:
                    meta.append(
                        f"# 当前显示残差: {display_order}阶 PV = "
                        f"{display_model['residual_pv_um']:.3f} µm | RMS = "
                        f"{display_model['residual_rms_um']:.3f} µm")
            meta.append('# 当前显示面型实际指标: ' + json.dumps(display_values, ensure_ascii=False, default=lambda value: value.tolist() if isinstance(value, np.ndarray) else str(value)))
            meta.extend(f"# {line}" for line in self._import_trace_text(self.import_info))
            if quality['warning']:
                meta.append(f"# 警告: {quality['warning']}")
            source_metadata = self.import_info.get('metadata') or {}
            if source_metadata:
                meta.append("# 源文件前置参数: " + json.dumps(source_metadata, ensure_ascii=False, sort_keys=True))
            if self.last_metrics is not None:
                m = self.last_metrics
                meta += [
                    f"# 拟合平面: Z = {m['a']:.6e}*X + {m['b']:.6e}*Y + {m['c']:.6e}  (单位 mm)",
                    f"# Rx = {m['rx']:.2f} µrad | Ry = {m['ry']:.2f} µrad (符号约定需标准件校准)",
                    f"# PV(BF平面法向) = {m['pv']:.3f} µm | TTV(原始Z极差) = {m['ttv']:.3f} µm | 平均Z = {m['mean_z']:.5f} mm",
                ]
                for order, hm in sorted((m.get('high_order') or {}).items()):
                    meta.append(
                        f"# {order}阶去除后残差: PV = {hm['residual_pv_um']:.3f} µm | "
                        f"RMS = {hm['residual_rms_um']:.3f} µm | R² = {hm['r_squared']:.6f}")
            if roi_info['shape_lines']:
                meta.append("# ROI形状: " + "；".join(roi_info['shape_lines'][:8]))
                if len(roi_info['shape_lines']) > 8:
                    meta.append(f"# ROI形状: 另有 {len(roi_info['shape_lines']) - 8} 个未列出")
            meta.append("# 提示: 用 pandas.read_csv(file, comment='#') 可自动跳过本说明头")

            with open(path, 'w', encoding='utf-8-sig', newline='') as f:
                f.write("\n".join(meta) + "\n")
                df_out.to_csv(f, index=False)
            self.statusBar().showMessage(f"已导出 {len(fz)} 点到 {path}", 5000)
        except Exception as e:
            QMessageBox.critical(self, "导出失败", str(e))

    def _capture_batch_params(self):
        """快照当前界面用于批量处理的参数（与具体文件无关）。
        导入Recipe会先把参数写入界面，所以这里读到的就是Recipe或手动调好的设置。"""
        unit_m = {"mm": 1.0, "µm": 1e-3, "nm": 1e-6}
        mode = self.cb_filter.currentIndex()
        filter_text = self.cb_filter.currentText()
        if mode == 2:
            filter_text += f" (k={self.spin_k.value()}, 阈值={self.spin_thresh.value()}µm)"
        elif mode == 3:
            filter_text += (f" (残差基准={self.cb_sigma_residual.currentText()}, "
                            f"σ={self.spin_sigma.value()}, 迭代上限={self.spin_sigma_iter.value()})")
        elif mode == 4:
            filter_text += f" (空间σ={self.spin_gaussian_sigma.value():.4g} mm, 不补孔)"
        pipeline = list(self.transform_pipeline)
        return {
            'x_col': self.cb_x_col.currentText(),
            'derived_columns': copy.deepcopy(getattr(self, 'derived_columns', [])),
            'worksheet': copy.deepcopy(getattr(self, 'worksheet_data', None)),
            'y_col': self.cb_y_col.currentText(),
            'z_col': self.cb_z_col.currentText(),
            'x_unit': self.cb_x_unit.currentText(),
            'y_unit': self.cb_y_unit.currentText(),
            'z_unit': self.cb_z_unit.currentText(),
            'ux': unit_m[self.cb_x_unit.currentText()],
            'uy': unit_m[self.cb_y_unit.currentText()],
            'uz': unit_m[self.cb_z_unit.currentText()],
            'pipeline': pipeline,
            'pipeline_text': pose_pipeline_text(pipeline),
            'mode': mode,
            'k': self.spin_k.value(),
            'threshold_mm': self.spin_thresh.value() * 1e-3,
            'sigma_k': self.spin_sigma.value(),
            'sigma_iters': self.spin_sigma_iter.value(),
            'sigma_residual_order': str(self.cb_sigma_residual.currentData() or 'order1'),
            'gaussian_sigma_mm': float(self.spin_gaussian_sigma.value()),
            'detrend_order': self._current_detrend_order(),
            'filter_text': filter_text,
            'display_surface_mode': getattr(self, 'display_surface_mode', 'raw'),
            'render_config': {'xy_mode': self.canvas.xy_mode.currentData(),
                              'color_scale_mode': self.cb_color_scale.currentData(),
                              'color_scale': self.cb_color_scale.config(),
                              'xy_raster_max_side': 1200},
            'display_detrended': self.display_detrended,
            'roi_enabled': bool(self.roi_enabled),
            'roi_shapes': [dict(r) for r in self.roi_shapes],
            'input_layout_mode': str(getattr(self, 'input_layout_mode', 'point_table') or 'point_table'),
            'height_matrix_pitch_x_um': float(getattr(self, 'height_matrix_pitch_x_um', 10.0)),
            'height_matrix_pitch_y_um': float(getattr(self, 'height_matrix_pitch_y_um', 10.0)),
            'pixel_origin_x': float(getattr(self, 'pixel_origin_x', 0.0)),
            'pixel_origin_y': float(getattr(self, 'pixel_origin_y', 0.0)),
        }

    def batch_process(self):
        """多选文件批量处理：沿用当前界面(或已导入Recipe)的设置，逐个出报告图+汇总表。"""
        if self.cb_x_col.count() == 0:
            QMessageBox.warning(
                self, "请先配置参数",
                "批量处理会沿用当前界面的列映射/单位/旋转/滤波设置。\n"
                "请先载入其中一个文件、调好参数(或导入Recipe)，再点批量处理。")
            return
        files, _ = QFileDialog.getOpenFileNames(
            self, "批量选择测量数据 (可多选)", dialog_initial_path('import'),
            FormatRegistry().file_filter())
        if not files:
            return
        remember_dialog_path('import', files[0])
        outdir = QFileDialog.getExistingDirectory(
            self, "选择结果输出文件夹", dialog_initial_path('export'))
        if not outdir:
            return
        remember_dialog_path('export', outdir, directory=True)
        p = self._capture_batch_params()
        confirm = (
            f"将批量处理 {len(files)} 个文件，沿用当前设置：\n\n"
            f"列映射: X={p['x_col']}({p['x_unit']})  Y={p['y_col']}({p['y_unit']})  Z={p['z_col']}({p['z_unit']})\n"
            f"变换路径: {p['pipeline_text']}\n"
            f"滤波模式: {p['filter_text']}\n\n"
            f"ROI: {self._roi_report_info(roi_enabled=p['roi_enabled'], roi_shapes=p['roi_shapes'])['summary']}\n\n"
            f"每个文件输出: result_<原文件名>.png（含主页面指标+四视图）\n"
            f"另生成: result_batch_summary.csv（指标汇总表）\n"
            f"输出目录: {outdir}\n\n"
            f"注意: 批量仅用自动滤波和当前 ROI，不含手动框选删点；\n请确认所有文件为同一设备、同样列格式。")
        if QMessageBox.question(
                self, "确认批量处理", confirm,
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel) != QMessageBox.StandardButton.Yes:
            return

        self._run_background_task(
            "批量处理",
            lambda progress, cancel: self._run_batch(
                files, outdir, p, progress, cancel),
            self._finish_batch_process,
            deliver_result_when_cancelled=True,
        )

    def _finish_batch_process(self, payload):
        results = payload['results']
        outdir = payload['outdir']
        summary_path = payload.get('summary_path')
        self._update_import_status_label()
        ok = [r for r in results if r['status'] == 'ok']
        fail = [r for r in results if r['status'] == 'fail']
        cancelled = [r for r in results if r['status'] == 'cancelled']
        was_cancelled = bool(payload.get('cancelled'))
        title = "批量处理已取消" if was_cancelled else "批量处理完成"
        msg = (f"{title}：成功 {len(ok)} / 失败 {len(fail)} / 未处理 {len(cancelled)}\n"
               f"输出目录：{outdir}\n"
               f"报告图：result_<原文件名>.png\n"
               f"{'Partial汇总' if was_cancelled else '汇总表'}："
               f"{Path(summary_path).name if summary_path else '未生成'}")
        if fail:
            preview = "\n".join(f"  ✗ {r['file']}: {r['error']}" for r in fail[:8])
            if len(fail) > 8:
                preview += f"\n  …其余 {len(fail) - 8} 个失败未列出"
            msg += "\n\n失败清单：\n" + preview
        self._show_status(
            f"{title}：成功 {len(ok)} / 失败 {len(fail)} / 未处理 {len(cancelled)}，输出至 {outdir}",
            10000)
        (QMessageBox.warning if fail or was_cancelled else QMessageBox.information)(
            self, "批量处理结果", msg)

    @staticmethod
    def _unique_batch_summary_path(output_dir, partial=False):
        output_dir = Path(output_dir)
        stem = 'result_batch_summary_PARTIAL' if partial else 'result_batch_summary'
        candidate = output_dir / f'{stem}.csv'
        suffix = 2
        while candidate.exists():
            candidate = output_dir / f'{stem}_{suffix}.csv'
            suffix += 1
        return candidate

    def _batch_roi_shapes_for_dataset(self, shapes, x, y, z, matrix_rc=None):
        """Clone recipe ROI state and bind runtime-only values to this dataset."""
        prepared = copy.deepcopy(shapes or [])
        finite = np.isfinite(x) & np.isfinite(y) & np.isfinite(z)
        finite_idx = np.flatnonzero(finite)
        smart_masks = []
        for roi in prepared:
            if roi.get('type') == 'smart_face' and roi.get('enabled', True):
                if len(finite_idx):
                    seed_x = float(roi.get('seed_x', 0.0))
                    seed_y = float(roi.get('seed_y', 0.0))
                    local = int(np.argmin(
                        (x[finite_idx] - seed_x) ** 2 +
                        (y[finite_idx] - seed_y) ** 2))
                    roi['seed_index'] = int(finite_idx[local])
                    smart_mask = self._smart_face_keep_mask_for_arrays(
                        x, y, z, roi, matrix_rc=matrix_rc)
                    roi['point_count_at_create'] = int(smart_mask.sum())
                    smart_masks.append(smart_mask)
                else:
                    roi.pop('seed_index', None)
        scope = finite.copy()
        if smart_masks:
            scope &= np.logical_or.reduce(smart_masks)

        # XY is the geometric base range. XZ/YZ are then replayed by first
        # appearance; ROIs in the same view share one pre-view fit scope and OR.
        xy_rois = [r for r in prepared if r.get('enabled', True)
                   and r.get('type') != 'smart_face'
                   and str(r.get('view', 'XY')).upper() == 'XY']
        if xy_rois:
            xy_masks = [self._manual_roi_mask_for_arrays(x, y, z, roi) for roi in xy_rois]
            scope &= np.logical_or.reduce(xy_masks)

        view_order = []
        for roi in prepared:
            view = str(roi.get('view', 'XY')).upper()
            if (roi.get('enabled', True) and roi.get('type') != 'smart_face'
                    and view in ('XZ', 'YZ') and view not in view_order):
                view_order.append(view)
        for view in view_order:
            view_rois = [r for r in prepared if r.get('enabled', True)
                         and r.get('type') != 'smart_face'
                         and str(r.get('view', 'XY')).upper() == view]
            fit_idx = np.flatnonzero(scope)
            for roi in view_rois:
                display_mode = str(roi.get('display_mode', 'raw_z_mm'))
                if display_mode in ('detrended_um', 'residual_1_um'):
                    order = 1
                else:
                    match = re.fullmatch(r'residual_([23])_um', display_mode)
                    order = int(match.group(1)) if match else None
                if order is not None and len(fit_idx) >= 3:
                    roi['display_polynomial_model'] = fit_polynomial_surface(
                        x[fit_idx], y[fit_idx], z[fit_idx], order)
                    roi['display_plane_coeffs'] = None
            view_masks = [self._manual_roi_mask_for_arrays(x, y, z, roi)
                          for roi in view_rois]
            if view_masks:
                scope &= np.logical_or.reduce(view_masks)
        return prepared

    def _run_batch(self, files, outdir, params, progress=None, cancel_event=None):
        """逐文件执行 读入→映射→变换→滤波→拟合→出报告图，并写汇总CSV；返回结果列表。
        批量期间会临时改动 import_info，结束后恢复，避免污染主界面当前视图状态。"""
        saved_info = dict(self.import_info)
        saved_note = self.last_import_note
        results, summary_rows = [], []
        out = Path(outdir)
        reserved_outputs = set()
        cancelled = False
        saved_smart_topology_cache = getattr(self, '_smart_topology_cache', None)
        saved_smart_roi_mask_cache = getattr(self, '_smart_roi_mask_cache', None)
        saved_effective_key = getattr(self, '_effective_roi_mask_cache_key', None)
        saved_effective_mask = getattr(self, '_effective_roi_mask_cache', None)
        self._smart_topology_cache = {}
        self._smart_roi_mask_cache = {}
        self._effective_roi_mask_cache_key = None
        self._effective_roi_mask_cache = None

        try:
            total_files = max(1, len(files))
            for file_index, path in enumerate(files):
                if cancel_event is not None and cancel_event.is_set():
                    cancelled = True
                    for pending in files[file_index:]:
                        pending_name = Path(pending).name
                        results.append({'status': 'cancelled', 'file': pending_name,
                                        'source': str(Path(pending).resolve()),
                                        'error': '未处理'})
                        summary_rows.append({
                            '状态': 'cancelled / 未处理', '文件': pending_name,
                            '源文件完整路径': str(Path(pending).resolve()),
                            '报告完整路径': '', 'warnings': '用户取消，未处理',
                        })
                    break
                # Runtime cache is valid only inside this file. Arrays in another
                # file may reuse the same pointer/shape and must never hit it.
                self._smart_topology_cache.clear()
                self._smart_roi_mask_cache.clear()
                self._effective_roi_mask_cache_key = None
                self._effective_roi_mask_cache = None
                name = Path(path).name
                if progress is not None:
                    progress(int(file_index * 100 / total_files), f"正在处理 {file_index + 1}/{total_files}: {name}")
                try:
                    df_raw = self._read_table(path)
                    if params.get('worksheet'):
                        from ..worksheet import Worksheet
                        sheet = Worksheet(df_raw, params['worksheet'])
                        df_raw = sheet.evaluate(cancel_event)
                        self.import_info['derived_columns'] = sheet.descriptors()
                        self.import_info['worksheet'] = params['worksheet']
                    elif params.get('derived_columns'):
                        from ..data_preview import derive_columns
                        df_raw = derive_columns(df_raw, params['derived_columns'], cancel_event)
                        self.import_info['derived_columns'] = params['derived_columns']
                    import_info_snap = dict(self.import_info)
                    for col in (params['x_col'], params['y_col'], params['z_col']):
                        if col not in df_raw.columns:
                            raise ValueError(f"列 '{col}' 不在文件列 {list(df_raw.columns)[:6]} 中（列格式不一致？）")
                    d = pd.DataFrame({
                        'X': pd.to_numeric(df_raw[params['x_col']], errors='coerce'),
                        'Y': pd.to_numeric(df_raw[params['y_col']], errors='coerce'),
                        'Z': pd.to_numeric(df_raw[params['z_col']], errors='coerce'),
                    })
                    if '_matrix_row' in df_raw.columns and '_matrix_col' in df_raw.columns:
                        d['_matrix_row'] = pd.to_numeric(df_raw['_matrix_row'], errors='coerce')
                        d['_matrix_col'] = pd.to_numeric(df_raw['_matrix_col'], errors='coerce')
                    d = d.dropna(subset=['X', 'Y', 'Z'])
                    if len(d) < 3:
                        raise ValueError("有效数据点少于 3 个")
                    generic_pixel = (
                        params.get('input_layout_mode') == 'pixel_xy'
                        and not import_info_snap.get('format_extension_id')
                        and import_info_snap.get('source_format') != 'Zygo XYZ Data File - Format 1')
                    if generic_pixel:
                        pixel_x = d['X'].to_numpy(dtype=float)
                        pixel_y = d['Y'].to_numpy(dtype=float)
                        rounded_x = np.rint(pixel_x)
                        rounded_y = np.rint(pixel_y)
                        if (np.max(np.abs(pixel_x - rounded_x)) > 1e-6 or
                                np.max(np.abs(pixel_y - rounded_y)) > 1e-6):
                            raise ValueError("Pixel X/Y 必须为整数像素序号；请检查导入类型或列映射。")
                        d['_matrix_col'] = rounded_x.astype(np.int64)
                        d['_matrix_row'] = rounded_y.astype(np.int64)
                        pitch_x_um = float(params.get('height_matrix_pitch_x_um', 10.0))
                        pitch_y_um = float(params.get('height_matrix_pitch_y_um', 10.0))
                        origin_x = float(params.get('pixel_origin_x', 0.0))
                        origin_y = float(params.get('pixel_origin_y', 0.0))
                        x = (pixel_x - origin_x) * pitch_x_um / 1000.0
                        y = (pixel_y - origin_y) * pitch_y_um / 1000.0
                        import_info_snap.update({
                            'input_semantics': 'pixel_xy',
                            'sampling_pitch_x_um': pitch_x_um,
                            'sampling_pitch_y_um': pitch_y_um,
                            'pixel_origin_x': origin_x,
                            'pixel_origin_y': origin_y,
                        })
                    else:
                        x = d['X'].values * params['ux']
                        y = d['Y'].values * params['uy']
                    z = d['Z'].values * params['uz']
                    x, y, z = self._apply_transform_pipeline(x, y, z, params['pipeline'])
                    matrix_rc = None
                    if '_matrix_row' in d.columns and '_matrix_col' in d.columns:
                        matrix_rc = (d['_matrix_row'].to_numpy(dtype=int), d['_matrix_col'].to_numpy(dtype=int))
                    n_total = len(z)
                    file_roi_shapes = self._batch_roi_shapes_for_dataset(
                        params.get('roi_shapes', []), x, y, z, matrix_rc=matrix_rc)
                    if self._roi_is_active(params.get('roi_enabled', False), file_roi_shapes):
                        roi_mask = self._roi_keep_mask_for_arrays(
                            x, y, z, file_roi_shapes,
                            params.get('roi_enabled', False), matrix_rc)
                        roi_idx = np.where(roi_mask)[0]
                        if len(roi_idx) < 3:
                            raise ValueError("ROI 内有效数据点少于 3 个")
                    else:
                        roi_mask = np.ones(n_total, dtype=bool)
                        roi_idx = np.arange(n_total)
                    bx, by, bz = x[roi_idx], y[roi_idx], z[roi_idx]
                    roi_z = z
                    filter_result = self.filter_keep_mask(
                        bx, by, bz, params['mode'],
                        k=params['k'], threshold_mm=params['threshold_mm'],
                        sigma_k=params['sigma_k'], sigma_iters=params['sigma_iters'],
                        sigma_residual_order=params.get('sigma_residual_order', 'order1'),
                        detrend_order=params.get('detrend_order', 1),
                        cancel_event=cancel_event, return_summary=True)
                    if isinstance(filter_result, tuple):
                        keep, sigma_summary = filter_result
                    else:
                        keep, sigma_summary = filter_result, None
                    if sigma_summary:
                        import_info_snap['sigma_clip'] = sigma_summary
                    if params['mode'] != 0 and keep.sum() < 3:
                        raise ValueError("滤波后有效点少于 3 个")
                    n_filtered = int(len(roi_idx) - keep.sum())
                    active_idx = roi_idx[keep]
                    fx, fy, fz = x[active_idx], y[active_idx], z[active_idx]
                    if params['mode'] == 4:
                        active_matrix_rc = None
                        if matrix_rc is not None:
                            active_matrix_rc = (
                                np.asarray(matrix_rc[0])[active_idx],
                                np.asarray(matrix_rc[1])[active_idx])
                        fz, spatial_summary = self.spatial_gaussian_filter(
                            fx, fy, fz,
                            sigma_mm=params.get('gaussian_sigma_mm', 0.05),
                            matrix_rc=active_matrix_rc,
                            cancel_event=cancel_event, return_summary=True)
                        z = z.copy()
                        z[active_idx] = fz
                        import_info_snap['spatial_gaussian'] = spatial_summary
                    metrics = self.compute_plane_metrics(fx, fy, fz)
                    roi_info = self._roi_report_info(
                        x, y, roi_z, params.get('roi_enabled', False), file_roi_shapes, matrix_rc)
                    fig = self._render_report_figure(
                        name, x, y, z, active_idx, metrics, n_filtered,
                        params['pipeline_text'], params['filter_text'],
                        import_info_snap, params['display_surface_mode'], roi_info=roi_info,
                        render_config=params.get('render_config'),
                        overview_idx=np.arange(n_total),
                        roi_mask_all=(roi_mask if roi_info.get('enabled') else None),
                        manual_deletion_text='关闭（批量处理不含手动删点）')
                    out_png = self._unique_batch_report_path(out, path, reserved_outputs)
                    fig.savefig(str(out_png), dpi=150)
                    plt.close(fig)
                    results.append({'status': 'ok', 'file': name, 'source': str(Path(path).resolve()),
                                    'out': str(out_png.resolve())})
                    quality = self._metric_quality_from_import(import_info_snap)
                    summary_rows.append({
                        '状态': 'ok', '文件': name, '源文件完整路径': str(Path(path).resolve()),
                        '报告完整路径': str(out_png.resolve()),
                        '总点数': n_total, '参与拟合': int(len(active_idx)),
                        '结果质量': quality['label'],
                        'sampled': bool(import_info_snap.get('sampled', False)),
                        'extrema_preserved': bool(import_info_snap.get('extrema_preserved', True)),
                        'warnings': quality.get('warning', ''),
                        'ROI保留': int(len(roi_idx)) if roi_info.get('enabled') else '',
                        '滤波剔除': n_filtered,
                        '平均Z_mm': round(metrics['mean_z'], 6),
                        'PV_um': round(metrics['pv'], 3), 'TTV_um': round(metrics['ttv'], 3),
                        'Rx_urad': round(metrics['rx'], 2), 'Ry_urad': round(metrics['ry'], 2),
                        '平面方程': f"Z={metrics['a']:.6e}X+{metrics['b']:.6e}Y+{metrics['c']:.6f}",
                    })
                except Exception as e:
                    results.append({'status': 'fail', 'file': name,
                                    'source': str(Path(path).resolve()), 'error': str(e)})
                    summary_rows.append({
                        '状态': 'fail', '文件': name,
                        '源文件完整路径': str(Path(path).resolve()),
                        '报告完整路径': '', 'warnings': str(e),
                    })
            if summary_rows:
                summary_path = self._unique_batch_summary_path(out, partial=cancelled)
                pd.DataFrame(summary_rows).to_csv(summary_path, index=False, encoding='utf-8-sig')
            else:
                summary_path = None
            if progress is not None and not cancelled:
                progress(100, "批量处理完成")
        finally:
            self.import_info = saved_info
            self.last_import_note = saved_note
            self._smart_topology_cache = saved_smart_topology_cache
            self._smart_roi_mask_cache = saved_smart_roi_mask_cache
            self._effective_roi_mask_cache_key = saved_effective_key
            self._effective_roi_mask_cache = saved_effective_mask
            if progress is None:
                self._update_import_status_label()
        return {'results': results, 'outdir': str(out),
                'summary_path': str(summary_path) if summary_path else '',
                'cancelled': cancelled}

    @staticmethod
    def _unique_batch_report_path(output_dir, source_path, reserved_outputs=None):
        """Return a non-conflicting report path for duplicate stems and existing files."""
        output_dir = Path(output_dir)
        reserved_outputs = reserved_outputs if reserved_outputs is not None else set()
        base = output_dir / f"result_{Path(source_path).stem}.png"
        candidate = base
        suffix = 2
        while candidate.exists() or str(candidate).casefold() in reserved_outputs:
            candidate = output_dir / f"{base.stem}_{suffix}{base.suffix}"
            suffix += 1
        reserved_outputs.add(str(candidate).casefold())
        return candidate

    def _render_report_figure(self, source_name, tx, ty, tz, active_idx, metrics,
                              n_filtered, pipeline_text, filter_text,
                              import_info, display_surface_mode='raw', roi_info=None,
                              overview_idx=None, roi_mask_all=None, render_config=None,
                              xy_offset=None, manual_deletion_text=None):
        """生成包含主页面全部信息(指标文本 + 四视图)的报告图，返回 Figure(Agg后端)。"""
        # YaHei 同时含中文与 µ(U+00B5)，避免报告图里 µm/µrad 出现缺字方块；其余字体兜底
        plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
        plt.rcParams['axes.unicode_minus'] = False
        fig = Figure(figsize=(17, 9), constrained_layout=False)
        FigureCanvasAgg(fig)
        gs = fig.add_gridspec(2, 3, width_ratios=[1.15, 1.0, 1.0])
        # 左栏再切成 元信息 / 结果卡片 / 脚注 三段，互不重叠
        gs_left = gs[:, 0].subgridspec(20, 1)
        ax_meta = fig.add_subplot(gs_left[0:8, 0]); ax_meta.axis('off')
        ax_res = fig.add_subplot(gs_left[8:17, 0]); ax_res.axis('off')
        ax_foot = fig.add_subplot(gs_left[18:20, 0]); ax_foot.axis('off')
        ax3d = fig.add_subplot(gs[0, 1], projection='3d')
        ax_xy = fig.add_subplot(gs[0, 2])
        ax_xz = fig.add_subplot(gs[1, 1])
        ax_yz = fig.add_subplot(gs[1, 2])

        coeffs = metrics['coeffs']
        from ..rendering.settings import validate_display
        render_config = validate_display(render_config or {})
        xy_mode = render_config['xy_mode']
        if isinstance(display_surface_mode, bool):
            display_surface_mode = 'residual_1' if display_surface_mode else 'raw'
        display_surface_mode = str(display_surface_mode or 'raw')
        report_offset = (None if xy_offset is None else
                         (float(xy_offset[0]), float(xy_offset[1])))
        if roi_info is None:
            overlay_enabled = roi_mask_all is not None
            roi_info = {'enabled': overlay_enabled,
                        'summary': '开启' if overlay_enabled else '关闭',
                        'shape_lines': [], 'shapes': [],
                        'roi_enabled': overlay_enabled}
        # 绘图抽样（与主界面口径一致）；指标仍按全部参与拟合点
        plot_idx = np.asarray(active_idx, dtype=int)
        limit = self._display_limit()
        from ..rendering.lod import spatial_lod_indices, critical_indices
        from ..rendering.raster import raster_rgba, MAX_DETAIL_POINTS
        from ..rendering.xy_display import build_xy_display
        required = critical_indices(tx, ty, tz, plot_idx, coeffs)
        plot_idx = spatial_lod_indices(tx, ty, plot_idx, limit, required)
        detail_idx = plot_idx
        overview_idx = np.asarray(
            active_idx if overview_idx is None else overview_idx, dtype=int)
        raster_enabled = xy_mode == 'height'
        display_model = None
        display_order = None
        if display_surface_mode != 'raw':
            try:
                order = int(display_surface_mode.rsplit('_', 1)[1])
            except (ValueError, IndexError):
                order = 1
            fit_idx = np.asarray(active_idx, dtype=int)
            model = fit_polynomial_surface(tx[fit_idx], ty[fit_idx], tz[fit_idx], order)
            display_model = model
            display_order = order
            plot_z_all = (tz - evaluate_polynomial_surface(model, tx, ty)) * 1000.0
            zlab = f"{order}阶去除后残差 (µm)"
            ttl3d, txt, tyt = f"3D {order}阶去除后残差", f"X-{order}阶残差投影", f"Y-{order}阶残差投影"
        else:
            plot_z_all = tz
            zlab, ttl3d, txt, tyt = "Z (mm)", "3D 原始高度", "X-Z投影", "Y-Z投影"
        dx, dy = tx[detail_idx], ty[detail_idx]
        dz = plot_z_all[detail_idx]
        ox, oy, oz = tx[overview_idx], ty[overview_idx], plot_z_all[overview_idx]

        from ..plotting import color_scale_domains
        from matplotlib.colors import Normalize
        finite_overview = np.isfinite(ox) & np.isfinite(oy) & np.isfinite(oz)
        roi_active = bool(roi_info.get('enabled'))
        analysis_indices = (overview_idx[np.asarray(roi_mask_all, dtype=bool)[overview_idx]]
                            if roi_active and roi_mask_all is not None else
                            (None if roi_active else overview_idx))
        scales = color_scale_domains(tx,ty,plot_z_all,overview_idx,active_idx,
                                     roi_active,render_config['color_scale_mode'],
                                     analysis_indices=analysis_indices if n_filtered else None,
                                     color_config=render_config.get('color_scale'))
        report_cmap = scales.get('cmap', 'turbo')
        color_limits = scales['global_limits'] or (0.,1.)
        detail_limits = scales['detail_limits'] or color_limits
        sc = {'c': dz, 'cmap': report_cmap, 's': 14, 'alpha': 1., 'edgecolors': 'none',
              'vmin': detail_limits[0], 'vmax': detail_limits[1]}
        ax3d.scatter(dx, dy, dz, depthshade=False, **sc)
        ax3d.plot(tx[required],ty[required],plot_z_all[required],linestyle='None',
                  marker='o',markerfacecolor='none',markeredgecolor='#c2410c',markersize=7,zorder=9)
        ax3d.set_title(ttl3d); ax3d.set_xlabel("X (mm)"); ax3d.set_ylabel("Y (mm)"); ax3d.set_zlabel(zlab)
        if raster_enabled:
            from matplotlib.cm import ScalarMappable
            from matplotlib.colors import Normalize
            xmin, xmax, ymin, ymax = float(ox.min()), float(ox.max()), float(oy.min()), float(oy.max())
            padx, pady = max((xmax-xmin)*.05, 1e-6), max((ymax-ymin)*.05, 1e-6)
            membership = (np.asarray(roi_mask_all,dtype=bool)[overview_idx]
                          if roi_info.get('enabled') and roi_mask_all is not None else None)
            side = min(800,render_config['xy_raster_max_side'])
            aspect = (xmax-xmin+2*padx)/(ymax-ymin+2*pady)
            width, height = ax_xy.bbox.width, ax_xy.bbox.height
            size = (min(side,max(1,int(min(width,height*aspect)))),
                    min(side,max(1,int(min(height,width/aspect)))))
            r = build_xy_display(ox,oy,oz,(xmin-padx,xmax+padx,ymin-pady,ymax+pady),size,membership)
            ax_xy.imshow(raster_rgba(r,xy_mode,z_limits=color_limits,cmap=report_cmap),origin='lower',extent=r.extent,interpolation='nearest')
            # Keep the effective ROI height-coloured in exported reports.  The
            # overview still shows the surrounding source domain, but only
            # bins containing excluded points (and no retained points) are
            # muted.  The previous polarity covered the Smart ROI itself in
            # grey and made its surface shape impossible to read.
            overlay = np.zeros((*r.count.shape,4))
            if membership is not None:
                excluded_only = (r.count > 0) & (r.roi_count == 0)
                overlay[excluded_only] = [.42,.45,.50,.88]
            ax_xy.imshow(overlay,origin='lower',extent=r.extent,interpolation='nearest')
            m_xy = ScalarMappable(norm=Normalize(*color_limits),cmap=report_cmap)
        else:
            xy_indices = spatial_lod_indices(tx,ty,overview_idx,MAX_DETAIL_POINTS,
                                             critical_indices(tx,ty,plot_z_all,overview_idx))
            m_xy = ax_xy.scatter(tx[xy_indices], ty[xy_indices], c=plot_z_all[xy_indices],
                                 vmin=color_limits[0], vmax=color_limits[1], cmap=report_cmap, s=9, alpha=1.,
                                 edgecolors='none')
        if (not raster_enabled and roi_info.get('enabled') and roi_mask_all is not None
                and len(roi_mask_all) == len(tx)):
            excluded_overview = xy_indices[~np.asarray(roi_mask_all, dtype=bool)[xy_indices]]
            if len(excluded_overview):
                ax_xy.scatter(tx[excluded_overview], ty[excluded_overview], c='#80868b',
                              s=16, alpha=0.82, edgecolors='none')
        xy_title = 'XY 面型图' if raster_enabled else ('XY 原始点图' +
                    ('（显示抽样）' if len(xy_indices) < len(overview_idx) else '（全部点）'))
        ax_xy.set_title(xy_title); ax_xy.set_xlabel("X (mm)"); ax_xy.set_ylabel("Y (mm)")
        if roi_info.get('enabled') and roi_mask_all is not None:
            ax_xy.text(.01, .01, '有效 ROI：高度色  |  排除区：灰色',
                       transform=ax_xy.transAxes, ha='left', va='bottom', fontsize=8,
                       color='#344054', bbox={'facecolor':'white', 'edgecolor':'#d0d5dd',
                                              'alpha':.88, 'boxstyle':'round,pad=.25'})
        set_xy_equal_aspect(ax_xy)
        roi_shapes = roi_info.get('shapes')
        if report_offset is not None:
            roi_shapes = self._translated_roi_shapes_for_xy(
                roi_shapes, *report_offset)
        self._draw_roi_overlays(
            ax_xy, roi_shapes, roi_info.get('roi_enabled'), report=True)
        ax_xz.scatter(dx, dz, **sc); ax_xz.set_title(txt); ax_xz.set_xlabel("X (mm)"); ax_xz.set_ylabel(zlab)
        ax_yz.scatter(dy, dz, **sc); ax_yz.set_title(tyt); ax_yz.set_xlabel("Y (mm)"); ax_yz.set_ylabel(zlab)
        for ax in (ax_xy, ax_xz, ax_yz):
            ax.grid(True, linestyle=':', alpha=0.5)

        if len(dx) > 0:
            xx, yy = np.meshgrid(np.linspace(dx.min(), dx.max(), 10), np.linspace(dy.min(), dy.max(), 10))
            zz = np.zeros_like(xx) if display_surface_mode != 'raw' else coeffs[0] * xx + coeffs[1] * yy + coeffs[2]
            ax3d.plot_surface(xx, yy, zz, color='#3498db', alpha=0.3, edgecolor='none')
            set_surface_box_aspect(ax3d, dx, dy, dz, zoom=0.90, z_tick_count=3)
            # 颜色条：标明散点配色对应的高度/残差量级
            cbar = fig.colorbar(m_xy, ax=ax_xy, location='right',
                                shrink=0.80, aspect=28, pad=0.04)
            cbar.set_label('全局 · '+zlab, fontsize=10)
            if finite_overview.any() and np.ptp(oz[finite_overview]) == 0:
                from matplotlib.ticker import FuncFormatter
                cbar.set_ticks([float(oz[finite_overview][0])])
                cbar.formatter = FuncFormatter(lambda value, position: f'{value:.9g}')
                cbar.update_ticks()
            cbar.ax.tick_params(labelsize=8)
            if scales['local'] and scales['detail_limits'] is not None:
                from matplotlib.cm import ScalarMappable
                local_bar = fig.colorbar(ScalarMappable(norm=Normalize(*detail_limits),cmap=report_cmap),
                                         ax=ax3d,location='right',shrink=.80,aspect=28,pad=.04,panchor=False)
                local_bar.set_label('当前 ROI · '+zlab,fontsize=10)
                local_bar.ax.tick_params(labelsize=8)
                if scales['detail_flat'] is not None:
                    from matplotlib.ticker import FuncFormatter
                    local_bar.set_ticks([scales['detail_flat']])
                    local_bar.formatter = FuncFormatter(lambda value,position:f'{value:.9g}')
                    local_bar.update_ticks()

        # 顶部：元信息（较小字号）
        from ..display_metrics import display_metrics
        fit_idx = np.asarray(active_idx, dtype=int)
        metrics = display_metrics(tx[fit_idx], ty[fit_idx], tz[fit_idx], display_surface_mode, display_model)
        coeffs = metrics['coeffs']
        quality = self._metric_quality_from_import(import_info)
        relation = "≈" if quality['estimated'] else "="
        high_order_warnings = []
        fit_idx = np.asarray(active_idx, dtype=int)
        for order in (2, 3):
            try:
                condition = float(fit_polynomial_surface(
                    tx[fit_idx], ty[fit_idx], tz[fit_idx], order)['condition'])
            except ValueError:
                continue
            if condition > 1e8:
                high_order_warnings.append(f"{order}阶拟合病态(condition={condition:.2e})")
        from ..data_scale import source_counts
        source_records, source_valid, source_positions = source_counts(import_info)
        meta_lines = [
            f'源有效点: {source_valid.text()} | 最终计算: {len(active_idx):,}',
            f'XY: {"Raster / 完整显示源" if raster_enabled else "Scatter"} {len(overview_idx):,} | 3D/剖面 LOD: {len(detail_idx):,}',
            f"报告时间: {datetime.now():%Y-%m-%d %H:%M:%S}",
            f"数据来源: {source_name}",
            f"输入布局: {import_info.get('input_layout_mode', 'point_table')} | "
            f"导入方式: {import_info.get('strategy', '--')} | 抽样: {import_info.get('sampled', False)}",
            f"结果质量: {quality['label']}",
            f"源文件大小: {import_info.get('file_size_mb', 0.0):.1f} MB | 读入行: {import_info.get('import_rows', 0)}",
            f"有效点数: {import_info.get('valid_rows', len(tz))} | 参与拟合: {len(active_idx)} | 滤波剔除: {n_filtered}",
            f"变换路径: {pipeline_text}",
            f"滤波模式: {filter_text}",
            f"ROI: {roi_info.get('summary', '关闭')}",
            f"手动删除: {self._manual_deletion_summary() if manual_deletion_text is None else manual_deletion_text}",
            f"显示模式: {display_surface_mode}",
        ]
        if report_offset is not None:
            dx, dy = report_offset
            meta_lines.append(
                f"导出坐标原点: 有效扫描点集 XY 中心（X−{dx:.4f}, Y−{dy:.4f} mm）")
        import_trace = self._import_trace_text(import_info)
        if import_trace:
            meta_lines.extend([line for line in import_trace if ' 追溯: ' not in line][:8])
        if roi_info.get('shape_lines'):
            roi_shape_text = "；".join(roi_info['shape_lines'][:4])
            if len(roi_info['shape_lines']) > 4:
                roi_shape_text += f"；另 {len(roi_info['shape_lines']) - 4} 个"
            meta_lines.append(f"ROI形状: {self._short_report_text(roi_shape_text, 70)}")
        ax_meta.text(0.02, 0.98, "\n".join(meta_lines), va='top', ha='left',
                     fontsize=10.0, linespacing=1.55, color='#34495e', transform=ax_meta.transAxes)

        # 中部：关键结果卡片（大字号 + 高亮底色，手机上一眼可读）
        pv_title = '平面法向 PV' if display_surface_mode == 'raw' else '显示残差 PV'
        results_text = (
            "【分析结果】\n\n"
            f"平面方程   Z {relation} {metrics['a']:.4f}·X + {metrics['b']:.4f}·Y + {metrics['c']:.4f}\n\n"
            f"Mean Z       {relation} {metrics['mean_z']:.5f} mm\n"
            f"{pv_title}   {relation} {metrics['pv']:.3f} µm\n"
            f"TTV(Z 极差)   {relation} {metrics['ttv']:.3f} µm\n"
            f"当前 Z 的 Rx  {relation} {metrics['rx']:.2f} µrad\n"
            f"当前 Z 的 Ry  {relation} {metrics['ry']:.2f} µrad\n"
            f"3σ(总体 ddof=0) = {metrics['std3']:.3f} µm\n"
            f"指标显示口径: {display_surface_mode}\n"
        )
        if 'p97_half' in metrics and 'p97_half' in self._single_metric_config()['visible']:
            results_text += f"P97/2 = {metrics['p97_half']:.3f} µm\n"
        rules = metric_metadata(self._single_metric_config(),display_surface_mode)
        results_text += f"\np97_half_basis={rules['p97_half_basis']}\nmean_z_rule={rules['mean_z_rule']}"
        judgment = judgment_summary(self.current_judgment('single', metrics))
        if judgment:
            results_text += f"\n\n{judgment}"
        result_face = '#fff4e5' if quality['estimated'] else '#eaf2fb'
        result_edge = '#d97706' if quality['estimated'] else '#3498db'
        ax_res.text(0.02, 0.97, results_text, va='top', ha='left',
                    fontsize=13.5, linespacing=1.6, color='#11447a', transform=ax_res.transAxes,
                    bbox=dict(boxstyle='round,pad=0.7', facecolor=result_face,
                              edgecolor=result_edge, linewidth=2.0 if quality['estimated'] else 1.4))

        # 底部：脚注
        fit_warning_text = ("高阶警告: " + "；".join(high_order_warnings) + "\n"
                            if high_order_warnings else "")
        pv_note = ('PV 为相对最佳拟合平面的法向残差极差，仅去倾斜、未去曲率。'
                   if display_surface_mode == 'raw' else
                   'PV 为当前显示残差 Z 的极差，不再次去平面；Rx/Ry 也基于当前显示 Z。')
        foot_text = (f"警告: {quality['warning']}\n" if quality['warning'] else "") + fit_warning_text + (
                     "注: Rx≈+dZ/dY, Ry≈-dZ/dX，符号约定需标准件校准。\n"
                     + pv_note)
        ax_foot.text(0.02, 0.9, foot_text,
                     va='top', ha='left', fontsize=9, style='italic',
                     color='#b42318' if quality['warning'] or high_order_warnings else '#7f8c8d',
                     transform=ax_foot.transAxes)

        fig.suptitle(f"面型及Rxy分析报告 ({self.APP_VERSION})", fontsize=16, fontweight='bold')
        self._layout_report_text(fig, gs, (ax_meta, ax_res, ax_foot))
        return fig

    @staticmethod
    def _layout_report_text(fig, grid, axes):
        """Measure wrapped CJK text before allocating report sections in inches."""
        fig.set_layout_engine(None)
        grid.set_width_ratios([1.05, 1., 1.])
        grid.update(left=0.035, right=0.96, bottom=0.07, top=0.91,
                    wspace=0.35, hspace=0.38)
        renderer = fig.canvas.get_renderer()
        width = 4.75 * fig.dpi
        heights = []
        for ax in axes:
            label = ax.texts[0]
            wrapped = []
            for paragraph in label.get_text().split('\n'):
                line = ''
                for char in paragraph:
                    candidate = line + char
                    measured = renderer.get_text_width_height_descent(
                        candidate, label.get_fontproperties(), ismath=False)[0]
                    if line and measured > width:
                        wrapped.append(line)
                        line = char
                    else:
                        line = candidate
                wrapped.append(line)
            label.set_text('\n'.join(wrapped))
            heights.append(label.get_window_extent(renderer).height / fig.dpi + 0.36)
        height = max(9.0, sum(heights) + 1.25)
        fig.set_size_inches(17, height)
        # Pure Figure objects are not pyplot-managed: GridSpec.update does not
        # move their axes. Reapply specs after final page sizing, including the
        # nested slots reserved for colorbars.
        for plot_axis in fig.axes:
            if plot_axis not in axes:
                spec = plot_axis.get_subplotspec()
                if spec is not None:
                    cell = spec.get_position(fig)
                    plot_axis.set_position(cell)
                    if plot_axis.get_title():
                        plot_axis.set_title(plot_axis.get_title(), y=1.)
                        plot_axis.title.set_transform(fig.transFigure)
                        plot_axis.title.set_position((cell.x0+cell.width/2,cell.y1+.015))
        top = height - 0.8
        for ax, section_height in zip(axes, heights):
            ax.set_position([0.035, (top-section_height)/height,
                             4.9/17, section_height/height])
            ax.texts[0].set_position((0.02, 1-0.14/section_height))
            top -= section_height
