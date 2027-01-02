"""RecipeMixin extracted from the V3.9.3 application."""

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
from ..workers import TaskCancelled
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.patches import FancyBboxPatch, Rectangle as MplRectangle, Circle as MplCircle
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.widgets import RectangleSelector
from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QPushButton,
    QFileDialog, QLabel, QSplitter, QGroupBox, QGridLayout, QMessageBox,
    QScrollArea, QComboBox, QTabWidget, QDoubleSpinBox, QSpinBox, QCheckBox,
    QDialog, QDialogButtonBox, QFrame, QSizePolicy, QGraphicsDropShadowEffect,
    QStackedWidget, QSizeGrip,
)
from PyQt6.QtCore import Qt, QPoint, QPointF, QEvent, QSettings
from PyQt6.QtGui import QColor, QPixmap, QPainter, QPen
from scipy.spatial import cKDTree
from ..dialog_paths import dialog_initial_path, remember_dialog_path



class RecipeMixin:
    def _recipe_library(self):
        from ..recipe_library import RecipeLibrary
        if not hasattr(self, '_local_recipe_library'):
            self._local_recipe_library = RecipeLibrary()
        return self._local_recipe_library

    def open_recipe_manager(self):
        from ..recipe_dialog import RecipeLibraryDialog
        if getattr(self, '_task_thread', None) is None:
            RecipeLibraryDialog(self).exec()

    def _set_recipe_identity(self, name):
        self.current_recipe_name = str(name)
        short = str(name) if len(str(name)) <= 14 else str(name)[:13] + '…'
        self.btn_import_recipe.setText('Recipe' if self.width() < 1200 else 'Recipe · ' + short)
        self.btn_import_recipe.setToolTip(f'参数来源：{name}\n点击选择 Recipe 直接应用。')

    def save_recipe_to_library(self):
        if getattr(self,'matrix_panel',None) is not None and self.df_raw is None:
            from ..matrix_panel import NOTICE
            self._show_status(NOTICE,8000)
            return None
        from PyQt6.QtWidgets import QInputDialog
        name, ok = QInputDialog.getText(self, '保存当前参数到 Recipe 库',
                                       'Recipe 名称（同名会保留为新文件）：',
                                       text=getattr(self, 'current_recipe_name', ''))
        if not ok or not name.strip():
            return
        try:
            library = self._recipe_library()
            path = library.save(self._current_recipe_dict(), name)
            library.mark_used(path)
            self.current_recipe_path = Path(path)
            self._set_recipe_identity(name)
            self._show_status(f'Recipe 已保存到本机库：{path.name}', 6000)
        except (OSError, ValueError) as exc:
            QMessageBox.critical(self, 'Recipe 保存失败', str(exc))

    def load_library_recipe(self, path):
        if getattr(self,'matrix_panel',None) is not None and self.df_raw is None:
            from ..matrix_panel import NOTICE
            self._show_status(NOTICE,8000)
            return None
        from ..recipe_library import read_recipe
        if getattr(self, '_task_thread', None) is not None:
            return False
        try:
            data = read_recipe(path)
            name = str(data.get('library_metadata', {}).get('name') or Path(path).stem)
            if data.get('recipe_type') == 'SurfaceAnalyzerFeatureWorkflowRecipe':
                return self.open_feature_workflow(data, path)
            if data.get('recipe_type') == 'SurfaceAnalyzerCompositeRecipe':
                started=self.open_composite_run(data)
                if started:
                    try:self._recipe_library().mark_used(path)
                    except (OSError,ValueError) as exc:
                        self._show_status(f'组合任务已启动，但最近使用记录未保存：{exc}',8000)
                return bool(started)
            self.apply_recipe(data, path_hint=name, show_message=False)
            self.current_recipe_path = Path(path)
            self._set_recipe_identity(name)
            try:
                self._recipe_library().mark_used(path)
            except (OSError, ValueError) as exc:
                self._show_status(f'Recipe 已加载，但最近使用记录未保存：{exc}', 8000)
            return True
        except TaskCancelled:
            self._show_status('已取消 Recipe 公式回放，当前分析保持不变。',5000)
            return False
        except Exception as exc:
            QMessageBox.critical(self, 'Recipe 加载失败', str(exc))
            return False

    def _feature_workflow_module(self):
        module = next((m for m in self._extension_modules if m.key == 'generic-plane-fit'), None)
        if module is None or not hasattr(module, 'workflow_recipe'):
            raise ValueError('请安装支持流程 Recipe 的通用三维拟合拓展包。')
        return module

    def save_feature_workflow(self):
        from PyQt6.QtWidgets import QInputDialog
        try:
            data = self._feature_workflow_module().workflow_recipe()
            name, ok = QInputDialog.getText(self, '保存当前三维拟合流程',
                '流程名称（保存特征定义、输入处理、坐标系和转换目标，不包含测点）：')
            if not ok or not name.strip(): return
            path = self._recipe_library().save(data, name.strip())
            self._show_status('三维拟合流程已保存；在 Recipe 管理中双击运行：'+path.name, 8000)
        except (ValueError, OSError) as exc:
            QMessageBox.warning(self, '流程保存失败', str(exc))

    def open_feature_workflow(self, data, recipe_path=None):
        from ..feature_workflow import validate
        from ..feature_workflow_dialog import WorkflowInputsDialog
        from ..composite_runner import process_group, load_snapshot
        from ..dialog_paths import dialog_initial_path, remember_dialog_path
        from PyQt6.QtCore import QTimer
        from datetime import datetime
        validate(data)
        module = self._feature_workflow_module()
        paths = [entry.path for entry in getattr(self, '_workspace_files', []) if entry.path.is_file()]
        current = self.import_info.get('source_path')
        if current and Path(current).is_file() and Path(current) not in paths: paths.append(Path(current))
        dialog = WorkflowInputsDialog(data, paths, self)
        if not dialog.auto_bound and dialog.exec() != QDialog.DialogCode.Accepted: return False
        files = dialog.bindings()
        directory = QFileDialog.getExistingDirectory(self, '选择三维流程输出目录', dialog_initial_path('export'))
        if not directory: return False
        remember_dialog_path('export', directory, directory=True)
        output = Path(tempfile.mkdtemp(prefix='3D_'+datetime.now().strftime('%Y%m%d_%H%M%S')+'_', dir=directory))
        def work(progress, cancelled):
            result = process_group(data, files, output, progress, cancelled,
                                   worker='feature_workflow', idle_timeout=120)
            progress(98, '加载本次拟合结果')
            payload = load_snapshot(output)
            payload['angle_mode'] = data.get('angle_mode', '投影倾角')
            payload['angle_unit'] = data['angle_unit']
            return result, payload
        def accept(value):
            result, payload = value
            module.apply_workflow_result(payload)
            if recipe_path:
                try: self._recipe_library().mark_used(recipe_path)
                except (OSError,ValueError): pass
            self._show_status('三维流程完成，报告和转换点集：'+str(output), 15000)
        # Let the existing Recipe library modal close before the task starts.
        QTimer.singleShot(0, lambda: self._run_background_task('运行三维拟合流程', work, accept,
            on_error=lambda exc: QMessageBox.critical(self, '三维流程失败', str(exc)+'\n运行记录：'+str(output))))
        return True

    def _current_recipe_dict(self):
        """导出当前界面参数，不包含测量数据本身。"""
        has_shift = any(str(a).startswith('SHIFT(') for a in self.transform_pipeline)
        extended_geometry = has_shift or any(str(a).startswith('RZ(') or a in ('FLIPZ','TURNOVER_X','TURNOVER_Y') for a in self.transform_pipeline) or any(r.get('type') in ('point','line') or r.get('angle_deg',0) for r in self.roi_shapes)
        return {
            'recipe_type': 'SurfaceRxyZxyAnalyzerRecipe',
            'schema_version': 14 if has_shift else 13 if self._has_image_location_recipe() else 12 if extended_geometry else ((11 if getattr(self, 'worksheet_data', None) else 10) if getattr(self, 'derived_columns', []) else 9),
            'worksheet': copy.deepcopy(getattr(self, 'worksheet_data', None)) if getattr(self, 'derived_columns', []) else None,
            'derived_columns': list(getattr(self, 'derived_columns', [])),
            'adjustment_config': self.adjustment_panel.fixture(),
            'app_version': self.APP_VERSION,
            'created_at': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'column_mapping': {
                'x_col': self.cb_x_col.currentText() if hasattr(self, 'cb_x_col') else '',
                'y_col': self.cb_y_col.currentText() if hasattr(self, 'cb_y_col') else '',
                'z_col': self.cb_z_col.currentText() if hasattr(self, 'cb_z_col') else '',
            },
            'units': {'x_unit': self.cb_x_unit.currentText(), 'y_unit': self.cb_y_unit.currentText(), 'z_unit': self.cb_z_unit.currentText()},
            'image_location': self._image_location_recipe_config(),
            'transform_pipeline': list(self.transform_pipeline),
            'filter': {'mode_index': int(self.cb_filter.currentIndex()), 'mode_text': self.cb_filter.currentText(), 'neighbor_k': int(self.spin_k.value()), 'threshold_um': float(self.spin_thresh.value()), 'sigma_k': float(self.spin_sigma.value()), 'sigma_iters': int(self.spin_sigma_iter.value()), 'sigma_residual_order': str(self.cb_sigma_residual.currentData() or 'order1'), 'gaussian_sigma_mm': float(self.spin_gaussian_sigma.value())},
            'input': {
                'layout_mode': str(getattr(self, 'input_layout_mode', 'point_table')),
                'search_start_row': int(getattr(self, 'import_search_start_row', 0)),
                'encoding': str(getattr(self, 'import_encoding', 'auto')),
                'delimiter': str(getattr(self, 'import_delimiter', 'auto')),
                'x_col_index': int(getattr(self, 'import_x_col', 0)),
                'y_col_index': int(getattr(self, 'import_y_col', 0)),
                'z_col_index': int(getattr(self, 'import_z_col', 0)),
                'x_unit_override': str(getattr(self, 'import_x_unit', 'auto')),
                'y_unit_override': str(getattr(self, 'import_y_unit', 'auto')),
                'z_unit_override': str(getattr(self, 'import_z_unit', 'auto')),
                'pixel_origin_x': float(getattr(self, 'pixel_origin_x', 0.0)),
                'pixel_origin_y': float(getattr(self, 'pixel_origin_y', 0.0)),
                'pitch_source': str(getattr(self, 'pitch_source', 'manual')),
            },
            'display': {
                'color_scale_mode': self.cb_color_scale.currentData(),
                'color_scale': self.cb_color_scale.config(),
                'xy_mode': self.canvas.xy_mode.currentData(),
                'xy_raster_max_side': 1200,
                'surface_mode': str(getattr(self, 'display_surface_mode', 'raw')),
                'detrended': bool(self.display_detrended),
            },
            'roi': {
                'enabled': bool(self.roi_enabled),
                'shapes': [dict(r) for r in self.roi_shapes],
            },
            'manual_deletion': self._manual_deletion_recipe_dict(),
            'large_file': {
                'mode': self._matching_bigfile_mode(),
                'auto_sample': bool(self.auto_sample_large_text),
                'sample_method': str(self.large_file_sample_method),
                'grid_count': int(self.large_text_grid_count),
                'stride_n': int(self.large_text_stride_n),
                'threshold_mb': int(self.large_text_threshold_mb),
                'import_limit': int(self.large_text_import_limit),
                'matrix_mode': getattr(self,'matrix_mode','legacy'),
                'matrix_axes': getattr(self,'matrix_axes',False),
                'matrix_analysis_threshold': int(getattr(self, 'matrix_analysis_threshold', 400000)),
                'display_limit': int(self.display_point_limit),
                'sampling_pitch_x_um': float(self.height_matrix_pitch_x_um),
                'sampling_pitch_y_um': float(self.height_matrix_pitch_y_um),
                # 旧字段别名暂时保留，便于旧版本回退读取。
                'matrix_pitch_x_um': float(self.height_matrix_pitch_x_um),
                'matrix_pitch_y_um': float(self.height_matrix_pitch_y_um),
                'matrix_z_unit': str(self.height_matrix_z_unit),
                'matrix_cols': int(getattr(self, 'height_matrix_cols', 0)),
                'matrix_rows': int(getattr(self, 'height_matrix_rows', 0)),
            },
            'gap': {'tolerance_mm': float(self.spin_tol.value()) if hasattr(self, 'spin_tol') else 0.05},
            'single_metrics': copy.deepcopy(self._single_metric_config()),
            'judgment': {k:v for k,v in self._judgment_spec().items()
                         if k != 'p97_half' or v is not None} if hasattr(self, '_judgment_spec') else {},
        }

    @staticmethod
    def _safe_set_combo_text(combo, text):
        if combo is None or text in (None, ''):
            return False
        idx = combo.findText(str(text))
        if idx >= 0:
            combo.setCurrentIndex(idx)
            return True
        return False

    def export_recipe(self):
        if getattr(self,'matrix_panel',None) is not None and self.df_raw is None:
            from ..matrix_panel import NOTICE
            self._show_status(NOTICE,8000)
            return None
        path, _ = QFileDialog.getSaveFileName(
            self, "导出Recipe", dialog_initial_path('export', "Surface_Rxy_ZXY.recipe.json"),
            "Recipe JSON (*.json);;All Files (*)")
        if not path:
            return
        remember_dialog_path('export', path)
        try:
            from ..recipe_library import atomic_json
            atomic_json(path, self._current_recipe_dict())
            self.statusBar().showMessage(f"Recipe已导出: {path}", 5000)
            QMessageBox.information(
                self, "Recipe导出成功",
                "已保存单位、列映射、物料旋转、滤波、ROI、大文件策略、Gap容差和手动删除操作。\n"
                f"{self._manual_deletion_summary()}")
        except Exception as e:
            QMessageBox.critical(self, "Recipe导出失败", str(e))

    def import_recipe(self):
        if getattr(self,'matrix_panel',None) is not None and self.df_raw is None:
            from ..matrix_panel import NOTICE
            self._show_status(NOTICE,8000)
            return None
        path, _ = QFileDialog.getOpenFileName(
            self, "导入Recipe", dialog_initial_path('import'),
            "Recipe JSON (*.json);;All Files (*)")
        if not path:
            return
        remember_dialog_path('import', path)
        try:
            with open(path, 'r', encoding='utf-8') as f:
                recipe = json.load(f)
            from ..recipe_library import validate_recipe
            validate_recipe(recipe)
            if recipe.get('recipe_type') == 'SurfaceAnalyzerFeatureWorkflowRecipe':
                self.open_feature_workflow(recipe, path)
                return
            if recipe.get('recipe_type') == 'SurfaceAnalyzerCompositeRecipe':
                self.open_composite_run(recipe)
                return
            if recipe.get('recipe_type') not in (None, 'SurfaceRxyZxyAnalyzerRecipe'):
                ret = QMessageBox.question(self, "Recipe类型不一致", "该JSON不一定是Surface Rxy ZXY Analyzer Recipe，是否仍尝试导入？", QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel)
                if ret != QMessageBox.StandardButton.Yes:
                    return
            self.apply_recipe(recipe, path_hint=Path(path).name)
            self.current_recipe_path = Path(path).resolve()
            self._set_recipe_identity(str(recipe.get('library_metadata', {}).get('name') or Path(path).stem))
        except TaskCancelled:
            self._show_status('已取消 Recipe 公式回放，当前分析保持不变。',5000)
        except Exception as e:
            QMessageBox.critical(self, "Recipe导入失败", str(e))

    def _apply_recipe_import_settings(self, recipe, *, persist=True):
        input_config = recipe.get('input', {}) or {}
        input_layout = str(input_config.get('layout_mode', getattr(self, 'input_layout_mode', 'point_table')))
        if input_layout in ('point_table', 'pixel_xy', 'height_matrix', 'zygo_xyz', 'sensofar_plux', 'fizeau_asc', 'fizeau_datx'):
            self.input_layout_mode = input_layout
            if persist:
                self.settings.setValue("input_layout_mode", self.input_layout_mode)
        self.import_encoding = str(input_config.get('encoding', getattr(self, 'import_encoding', 'auto')) or 'auto')
        self.import_delimiter = str(input_config.get('delimiter', getattr(self, 'import_delimiter', 'auto')) or 'auto')
        self.import_x_col = int(input_config.get('x_col_index', getattr(self, 'import_x_col', 0)) or 0)
        self.import_y_col = int(input_config.get('y_col_index', getattr(self, 'import_y_col', 0)) or 0)
        self.import_z_col = int(input_config.get('z_col_index', getattr(self, 'import_z_col', 0)) or 0)
        self.import_x_unit = str(input_config.get('x_unit_override', getattr(self, 'import_x_unit', 'auto')) or 'auto')
        self.import_y_unit = str(input_config.get('y_unit_override', getattr(self, 'import_y_unit', 'auto')) or 'auto')
        self.import_z_unit = str(input_config.get('z_unit_override', getattr(self, 'import_z_unit', 'auto')) or 'auto')
        self.pixel_origin_x = float(input_config.get('pixel_origin_x', getattr(self, 'pixel_origin_x', 0.0)) or 0.0)
        self.pixel_origin_y = float(input_config.get('pixel_origin_y', getattr(self, 'pixel_origin_y', 0.0)) or 0.0)
        # Recipes predating this field used the on-screen Pitch as an explicit manual value.
        legacy_pitch = recipe.get('large_file', {}) or {}
        explicit_pitch = any(k in legacy_pitch for k in ('sampling_pitch_x_um','sampling_pitch_y_um','matrix_pitch_x_um','matrix_pitch_y_um'))
        self.pitch_source = str(input_config.get('pitch_source') or ('manual' if explicit_pitch else 'auto'))
        if persist:
            self.settings.setValue("pitch_source", self.pitch_source)
        lf = recipe.get('large_file', {}) or {}
        self.large_file_mode = str(lf.get('mode', self.large_file_mode))
        self.auto_sample_large_text = bool(lf.get('auto_sample', self.auto_sample_large_text))
        self.large_file_sample_method = str(lf.get('sample_method', self.large_file_sample_method))
        if self.large_file_sample_method == 'stride':
            self.large_file_sample_method = 'file_position'
        if self.large_file_sample_method not in ('spatial_grid', 'file_position'):
            self.large_file_sample_method = 'file_position'
        def bounded_int(value, default, minimum, maximum):
            try:
                return max(minimum, min(int(value), maximum))
            except (TypeError, ValueError, OverflowError):
                return int(default)

        def bounded_float(value, default, minimum, maximum):
            try:
                return max(minimum, min(float(value), maximum))
            except (TypeError, ValueError, OverflowError):
                return float(default)

        self.large_text_grid_count = bounded_int(
            lf.get('grid_count'), self.large_text_grid_count, 0, 2000)
        self.large_text_stride_n = bounded_int(
            lf.get('stride_n'), self.large_text_stride_n, 1, 1000000)
        self.large_text_threshold_mb = bounded_int(
            lf.get('threshold_mb'), self.large_text_threshold_mb, 1, 4096)
        self.large_text_import_limit = bounded_int(
            lf.get('import_limit'), self.large_text_import_limit, 10000, 5000000)
        self.matrix_mode = lf.get('matrix_mode','legacy')
        self.matrix_axes = bool(lf.get('matrix_axes',False))
        self.matrix_analysis_threshold = bounded_int(
            lf.get('matrix_analysis_threshold'),
            getattr(self, 'matrix_analysis_threshold', 400000), 10000, 10000000)
        self.display_point_limit = bounded_int(
            lf.get('display_limit'), self.display_point_limit, 5000, 1000000)
        self.height_matrix_pitch_x_um = bounded_float(
            lf.get('sampling_pitch_x_um', lf.get('matrix_pitch_x_um')),
            self.height_matrix_pitch_x_um, 0.0001, 1e6)
        self.height_matrix_pitch_y_um = bounded_float(
            lf.get('sampling_pitch_y_um', lf.get('matrix_pitch_y_um')),
            self.height_matrix_pitch_y_um, 0.0001, 1e6)
        self.height_matrix_z_unit = self._normalize_unit_label(lf.get('matrix_z_unit', self.height_matrix_z_unit), self.height_matrix_z_unit)
        if 'search_start_row' in input_config:
            legacy_search_start = input_config.get('search_start_row')
        elif input_layout == 'height_matrix':
            legacy_search_start = 0
            for candidate in (
                    lf.get('matrix_start_row'),
                    input_config.get('height_matrix_start_row'),
                    recipe.get('height_matrix_start_row')):
                if candidate not in (None, '', 0, '0'):
                    legacy_search_start = candidate
                    break
            if legacy_search_start in (None, '', 0, '0'):
                legacy_search_start = input_config.get('data_start_row', 0)
        else:
            legacy_search_start = input_config.get('data_start_row', 0)
        self.import_search_start_row = bounded_int(
            legacy_search_start, getattr(self, 'import_search_start_row', 0),
            0, 10_000_000)
        self.height_matrix_cols = bounded_int(
            lf.get('matrix_cols'), getattr(self, 'height_matrix_cols', 0), 0, 100000)
        self.height_matrix_rows = bounded_int(
            lf.get('matrix_rows'), getattr(self, 'height_matrix_rows', 0), 0, 100000)
        self.large_file_mode = self._matching_bigfile_mode()

    def apply_recipe(self, recipe, path_hint='', remap_current_data=True, show_message=True, *, file_workspace=False, restore_cached=False):
        if getattr(self,'matrix_panel',None) is not None and self.df_raw is None:
            from ..matrix_panel import NOTICE
            self._show_status(NOTICE,8000)
            return None
        """将Recipe写入UI；若尚未载入数据，列映射名称会暂存，下一次载入文件后自动匹配。"""
        if recipe.get('recipe_type') == 'SurfaceAnalyzerFeatureWorkflowRecipe':
            raise ValueError('三维拟合流程请在 Recipe 管理中双击运行，不能作为单层参数应用。')
        if recipe.get('recipe_type') == 'SurfaceAnalyzerCompositeRecipe':
            raise ValueError('组合 Recipe 必须通过按角色选文件的运行入口执行，不能作为单层参数应用')
        try:
            schema_version = int(recipe.get('schema_version', 1) or 1)
        except (TypeError, ValueError, OverflowError):
            schema_version = 1
        if schema_version < 14 and any(str(a).startswith('SHIFT(') for a in recipe.get('transform_pipeline',[]) or []):
            raise ValueError('固定平移需要 Recipe schema 14')
        if schema_version > 14:
            raise ValueError(
                f"该 Recipe schema {schema_version} 高于当前支持的 schema 14，"
                "为避免覆盖未知字段，已停止加载。")
        if not restore_cached and not file_workspace:
            recipe=self._prepare_image_location_recipe(recipe)
        from ..adjustment_panel import validate_fixture, default_fixture
        # Validate formula/source compatibility before changing workspace settings.
        prepared_frame = None
        if self.absolute_raw_df is not None and not restore_cached:
            base = self.absolute_raw_df.drop(columns=[d['name'] for d in getattr(self, 'derived_columns', [])], errors='ignore')
            prepared_frame = self._prepare_derived_frame(base, recipe.get('derived_columns', []), recipe.get('worksheet'))
        from ..rendering.settings import validate_display
        render_display = validate_display(recipe.get('display', {}) or {})
        adjustment = validate_fixture(recipe.get('adjustment_config', default_fixture()))
        if recipe.get('image_location'):
            from ..image_location_recipe import validate_config
            validate_config(recipe['image_location'])
            self.optical_options.update(recipe['image_location']['alignment'])
        if not file_workspace:
            self.clear_parallel_surfaces()
            self.adjustment_panel.load_fixture(adjustment)
            self.adjustment_recipe_name = path_hint
        self.pending_recipe = recipe
        self._apply_recipe_import_settings(recipe, persist=not file_workspace)
        units = recipe.get('units', {}) or {}
        self._safe_set_combo_text(self.cb_x_unit, units.get('x_unit'))
        self._safe_set_combo_text(self.cb_y_unit, units.get('y_unit'))
        self._safe_set_combo_text(self.cb_z_unit, units.get('z_unit'))
        mapping = recipe.get('column_mapping', {}) or {}
        if not restore_cached:
            self._materialize_derived_columns(recipe.get('derived_columns', []), recipe.get('worksheet'), prepared_frame)
        applied_cols = []
        if self.cb_x_col.count() > 0 and self._safe_set_combo_text(self.cb_x_col, mapping.get('x_col')):
            applied_cols.append('X')
        if self.cb_y_col.count() > 0 and self._safe_set_combo_text(self.cb_y_col, mapping.get('y_col')):
            applied_cols.append('Y')
        if self.cb_z_col.count() > 0 and self._safe_set_combo_text(self.cb_z_col, mapping.get('z_col')):
            applied_cols.append('Z')
        self.import_info['display_limit'] = self.display_point_limit
        self.import_info['sample_method'] = self._sample_method_label()
        self.import_info['grid_count'] = self.large_text_grid_count
        self.import_info['stride_n'] = self.large_text_stride_n
        self.import_info['matrix_pitch_x_um'] = self.height_matrix_pitch_x_um
        self.import_info['matrix_pitch_y_um'] = self.height_matrix_pitch_y_um
        self.import_info['matrix_z_unit'] = self.height_matrix_z_unit
        self.import_info['search_start_row'] = self.import_search_start_row
        gap = recipe.get('gap', {}) or {}
        if not file_workspace and hasattr(self, 'spin_tol'):
            self.spin_tol.setValue(float(gap.get('tolerance_mm', self.spin_tol.value())))
        if not file_workspace and isinstance(recipe.get('judgment'), dict) and hasattr(self, 'set_judgment_spec'):
            self.set_judgment_spec(recipe['judgment'], persist=False)
        if not file_workspace and 'single_metrics' in recipe:
            self.set_single_metric_config(recipe['single_metrics'])
        if remap_current_data and self.absolute_raw_df is not None:
            self.apply_mapping(preserve_analysis_settings=True)
        valid_actions = {'CW90', 'CCW90', 'ROT180', 'SWAP', 'FLIPX', 'FLIPY', 'ORIGIN(0,0)'}
        from ..pose_operations import valid_action
        actions = recipe.get('transform_pipeline', []) or []
        if not all(valid_action(a) for a in actions):
            raise ValueError('Recipe包含不支持的姿态变换，请升级软件或检查Recipe')
        self.transform_pipeline = list(actions)
        self._invalidate_smart_roi_runtime_cache(
            topology=True, masks=True, reason='Recipe姿态或ROI定义已更新')
        self._update_pipeline_label()
        flt = recipe.get('filter', {}) or {}
        mode_index = max(0, min(int(flt.get('mode_index', 0)), self.cb_filter.count() - 1))
        self.cb_filter.blockSignals(True); self.cb_filter.setCurrentIndex(mode_index); self.cb_filter.blockSignals(False)
        self.spin_k.setValue(int(flt.get('neighbor_k', self.spin_k.value())))
        self.spin_thresh.setValue(float(flt.get('threshold_um', self.spin_thresh.value())))
        self.spin_sigma.setValue(float(flt.get('sigma_k', self.spin_sigma.value())))
        self.spin_sigma_iter.setValue(int(flt.get('sigma_iters', self.spin_sigma_iter.value())))
        self.spin_gaussian_sigma.setValue(float(
            flt.get('gaussian_sigma_mm', self.spin_gaussian_sigma.value())))
        sigma_model = str(flt.get('sigma_residual_order', 'order1') or 'order1')
        sigma_index = self.cb_sigma_residual.findData(sigma_model)
        self.cb_sigma_residual.setCurrentIndex(max(0, sigma_index))
        self._sync_filter_enabled()
        display_config = recipe.get('display', {}) or {}
        surface_mode = str(display_config.get('surface_mode') or
                           ('residual_1' if display_config.get('detrended', False) else 'raw'))
        valid_surface_modes = {'raw', 'residual_1', 'residual_2', 'residual_3'}
        if surface_mode not in valid_surface_modes:
            surface_mode = 'raw'
        display_index = self.cb_surface_display.findData(surface_mode)
        self.cb_surface_display.blockSignals(True)
        self.cb_surface_display.setCurrentIndex(display_index if display_index >= 0 else 0)
        self.cb_surface_display.blockSignals(False)
        self.display_surface_mode = surface_mode
        self.canvas.xy_mode.blockSignals(True)
        self.canvas.xy_mode.setCurrentIndex(self.canvas.xy_mode.findData(render_display['xy_mode']))
        self.canvas.xy_mode.blockSignals(False)
        self.canvas.xy_resolution.setCurrentIndex(0)
        self.cb_color_scale.blockSignals(True)
        self.cb_color_scale.set_config(render_display['color_scale'], emit=False)
        self.cb_color_scale.blockSignals(False)
        self.display_detrended = surface_mode != 'raw'
        self._update_surface_display_metrics()
        roi = recipe.get('roi', {}) or {}
        self.roi_enabled = bool(roi.get('enabled', self.roi_enabled))
        self.roi_shapes = self._clean_roi_shapes(roi.get('shapes', self.roi_shapes))
        self._invalidate_effective_roi_mask_cache()
        legacy_smart_count = sum(
            1 for shape in self.roi_shapes
            if shape.get('type') == 'smart_face' and int(shape.get('smart_algorithm_version', 1)) < 3)
        if hasattr(self, 'chk_roi_enable'):
            self.chk_roi_enable.blockSignals(True)
            self.chk_roi_enable.setChecked(self.roi_enabled)
            self.chk_roi_enable.blockSignals(False)
            self._refresh_roi_ui(update=False)
        deletion_result = {'status': 'pending' if self.df_raw is None else 'empty'}
        if restore_cached:
            deletion_result = self._last_deletion_replay or {'status': 'empty'}
        elif self.df_raw is not None:
            deletion_result = self._restore_manual_deletions(
                recipe.get('manual_deletion', {}) or {}, show_message=show_message)
        self._last_deletion_replay = deletion_result
        self._update_import_status_label()
        if self.df_raw is not None:
            if not restore_cached:
                self.update_analysis()
            self.pending_recipe = None
        if not restore_cached and not file_workspace:
            self._history_clear_current()
        msg = f"Recipe已导入{f'：{path_hint}' if path_hint else ''}。"
        if self.absolute_raw_df is None:
            msg += " 当前尚未载入数据，列映射将在下一次载入文件后自动尝试匹配。"
        elif applied_cols:
            msg += f" 已匹配列映射: {', '.join(applied_cols)}。"
        if deletion_result.get('status') == 'ok':
            msg += (f" 已重放 {deletion_result['operations']} 次手动删除，"
                    f"共删除 {deletion_result['deleted']:,} 点。")
        elif deletion_result.get('status') not in ('empty', 'pending'):
            msg += " 手动删除操作因校验未通过而未重放。"
        if legacy_smart_count:
            msg += (f" 含 {legacy_smart_count} 个旧版智能ROI，已按 legacy 算法重放以保持历史点数；"
                    "删除后重新抓面才会使用V3粗到细连续曲面算法。")
        if not file_workspace and not getattr(self, '_automation_mode', False) and (
                'single_metrics' in recipe or 'judgment' in recipe):
            self._save_limits()
        self.statusBar().showMessage(msg, 8000)
        if show_message:
            QMessageBox.information(self, "Recipe导入完成", msg)
