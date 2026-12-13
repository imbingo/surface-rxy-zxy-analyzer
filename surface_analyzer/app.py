"""Qt application shell for Surface Analyzer V5.0.0."""

import sys
import os
import re
import mmap
import json
import hashlib
import tempfile
import time
from collections import deque
from copy import deepcopy
from pathlib import Path
from datetime import datetime

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.patches import FancyBboxPatch, Rectangle as MplRectangle, Circle as MplCircle
from matplotlib.ticker import MaxNLocator
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.widgets import RectangleSelector
from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QPushButton,
    QFileDialog, QLabel, QSplitter, QGroupBox, QGridLayout, QMessageBox,
    QScrollArea, QComboBox, QTabWidget, QDoubleSpinBox, QSpinBox, QCheckBox,
    QDialog, QDialogButtonBox, QFrame, QSizePolicy, QGraphicsDropShadowEffect,
    QStackedWidget, QSizeGrip, QProgressBar, QMenu, QStyle, QListWidget, QListWidgetItem, QToolButton,
)
from .version import BUILD_NUMBER, DISPLAY_VERSION, SOURCE_COMMIT
from .runtime_profile import profile_settings
from PyQt6.QtCore import Qt, QPoint, QPointF, QEvent, QSettings, QThread, QTimer, QSize, pyqtSignal
from PyQt6.QtGui import (
    QAction,
    QColor, QPixmap, QPainter, QPen, QFont, QIcon, QFontDatabase, QShortcut, QKeySequence,
)
from scipy.spatial import cKDTree


from .config import (
    ACCENT, APP_VERSION, BIGFILE_MODE_PRESETS, DISPLAY_POINT_LIMIT,
    LARGE_TEXT_FILE_BYTES, LARGE_TEXT_IMPORT_LIMIT, MISSING_TEXT_TOKENS,
    PERFORMANCE_POLICY,
)
from .widgets import (
    NoWheelSpinBox, NoWheelDoubleSpinBox, NoWheelComboBox, SourceLabel, WorkspaceTabs, ROIRegionDelegate, ProjectionToolbar,
    MultiViewCanvas, ParallelismCanvas, GapMatchCanvas, EmptyStateOverlay,
)
from .plotting import (
    DEFAULT_3D_AZIMUTH, DEFAULT_3D_ELEVATION, MAIN_3D_SCENE_ZOOM,
    fit_surface_box_to_canvas, pad_surface_limits, display_color_limits,
    set_surface_box_aspect, set_xy_equal_aspect,
)
from .polynomial import fit_polynomial_surface, evaluate_polynomial_surface
from .mixins.analysis import AnalysisMixin
from .mixins.data_io import DataIOMixin
from .mixins.gap import GapAnalysisMixin
from .mixins.parallelism import ParallelismMixin
from .mixins.recipe import RecipeMixin
from .mixins.composite import CompositeMixin
from .mixins.roi import ROIMixin
from .optical_tools import OpticalToolsMixin
from .roi_tools import ROIToolsMixin
from .mixins.reporting import ReportingMixin
from .mixins.judgment import JudgmentMixin
from .widgets import AdaptiveMetricLabel, ResponsiveMetricLayout
from .workers import FunctionWorker
from .module_extensions import (
    ModuleExtensionRegistry, ModuleHost, validate_module_object,
)
from .rendering.raster import XY_RASTER_THRESHOLD
from .rendering.controller import XYRasterController
from .rendering.lod import spatial_lod_indices, critical_indices, LODCache
from .status_label import ImportStatusLabel
from .pose_icons import workspace_icon, pose_pixmap
from . import theme as ui_theme
from .theme import bind_icon, icon_color
from .mixins.file_workspace import FileWorkspaceMixin
from .image_location_tools import ImageLocationMixin


from .edit_history import ProcessingHistoryMixin, ProcessingKeys


class SurfaceAnalyzerPro(ImageLocationMixin, OpticalToolsMixin, ROIToolsMixin, ProcessingHistoryMixin, FileWorkspaceMixin, CompositeMixin, AnalysisMixin, DataIOMixin, GapAnalysisMixin, ParallelismMixin, RecipeMixin, ROIMixin, ReportingMixin, JudgmentMixin, QMainWindow):
    background_status = pyqtSignal(str, int)
    APP_VERSION = APP_VERSION
    SLOT_EMPTY_STYLE = "color: #7b8590; font-weight: 400;"
    DISPLAY_POINT_LIMIT = DISPLAY_POINT_LIMIT
    LARGE_TEXT_FILE_BYTES = LARGE_TEXT_FILE_BYTES
    LARGE_TEXT_IMPORT_LIMIT = LARGE_TEXT_IMPORT_LIMIT
    BIGFILE_MODE_PRESETS = BIGFILE_MODE_PRESETS
    MISSING_TEXT_TOKENS = MISSING_TEXT_TOKENS
    ACCENT = ACCENT

    def __init__(self, *, settings=None):
        super().__init__()
        app = QApplication.instance()
        if app is not None:
            family = "Microsoft YaHei UI"
            font_path = Path(os.environ.get('WINDIR', r'C:\Windows')) / 'Fonts' / 'msyh.ttc'
            if font_path.exists():
                font_id = QFontDatabase.addApplicationFont(str(font_path))
                loaded = QFontDatabase.applicationFontFamilies(font_id) if font_id >= 0 else []
                if loaded:
                    family = loaded[0]
            app.setFont(QFont(family, 9))
        self.setWindowTitle(f"面型及Rxy分析ZXY版 {DISPLAY_VERSION}")
        screen = app.primaryScreen().availableGeometry() if app and app.primaryScreen() else None
        if screen is not None:
            self.resize(min(1860, int(screen.width() * 0.94)), min(980, int(screen.height() * 0.92)))
        else:
            self.resize(1600, 900)

        # 数据流
        self.absolute_raw_df = None
        self.df_raw = None
        self.manual_mask = None
        self.temp_selected_mask = None
        self.manual_delete_operations = []
        self._manual_delete_mask_history = []
        self.pending_delete_operation = None
        self.active_idx = None
        self.transform_pipeline = []
        self.current_coeffs = None
        self.current_source_name = "--"   # 当前视图数据来源（文件名 / GAP结果）
        self.n_filtered = 0               # 最近一次滤波剔除点数
        self.last_metrics = None          # 最近一次分析指标（导出元数据用）
        self.last_sigma_summary = None
        self.last_spatial_filter_summary = None
        self._analysis_z_full = None
        self._sigma_async_result = None
        self._local_median_async_result = None
        self._spatial_async_result = None
        self._pending_sigma_reanalysis = False
        self._task_token = 0
        self._task_kind = None
        self._task_name = ''
        self._task_started_at = 0.0
        self._task_stage = ''
        self._retaining_threads = set()
        self._closing_after_task = False
        self._window_destroyed = False
        self.xy_filtered_display_mode = 'dimmed'  # dimmed / hide / raw
        self.display_surface_mode = 'raw' # raw / residual_1 / residual_2 / residual_3
        self.display_detrended = False    # 兼容旧Recipe；任意残差显示模式下为 True
        self.high_order_models = {}       # 当前参与拟合点的一至三阶显示诊断模型
        self._high_order_inputs = None
        self._analysis_revision = 0
        self._lod_cache = LODCache()
        self._projection_hover = {}
        self._projection_hover_trees = {}
        self._projection_hover_last_motion = 0.0
        self.last_import_note = ""        # 最近一次导入说明
        self.last_displayed_points = 0     # 最近一次绘图实际显示点数
        self.large_file_mode = 'standard'  # 大文件策略模式：fast / standard / precise / custom
        self.large_file_sample_method = 'file_position'  # V3.9.2 默认：文件位置均匀抽样，优先流畅
        self.large_text_grid_count = 0     # 0=自动；>0 为用户指定的 X/Y 单边网格数
        self.large_text_stride_n = 10      # 倍率降采样：每 N 行/像素取 1 个
        self.height_matrix_pitch_x_um = 47.242
        self.height_matrix_pitch_y_um = 47.242
        self.height_matrix_z_unit = "µm"
        self.height_matrix_cols = 0        # 0=自动/表头；>0 为人工指定矩阵列数
        self.height_matrix_rows = 0        # 0=自动/表头；>0 为人工指定矩阵行数
        self.import_search_start_row = 0    # 0=自动；>0 为1基正文搜索下界
        self.import_encoding = 'auto'
        self.import_delimiter = 'auto'
        self.import_x_col = 0               # 0=自动；>0 为1基列号
        self.import_y_col = 0
        self.import_z_col = 0
        self.import_x_unit = 'auto'
        self.import_y_unit = 'auto'
        self.import_z_unit = 'auto'
        self.pixel_origin_x = 0.0
        self.pixel_origin_y = 0.0
        self.settings = settings if settings is not None else profile_settings("SurfaceRxyZxyAnalyzer", "SurfaceAnalyzer")
        for legacy_start_key in (
                "import_start_row", "height_matrix_start_row",
                "matrix_start_row", "data_start_row"):
            self.settings.remove(legacy_start_key)
        saved_layout = str(self.settings.value("input_layout_mode", "point_table"))
        self.input_layout_mode = saved_layout if saved_layout in (
            'point_table', 'pixel_xy', 'height_matrix', 'zygo_xyz', 'sensofar_plux', 'fizeau_asc', 'fizeau_datx') else 'point_table'
        had_layout_setting = self.settings.contains("input_layout_mode")
        self.pitch_source = str(self.settings.value(
            "pitch_source", "auto"))
        self.use_system_frame = False
        self.recent_files = [str(x) for x in self.settings.value("recent_files", [], type=list)]
        self.roi_enabled = False           # 人工/Smart ROI 保留区域开关
        self.roi_shapes = []               # list[dict]，人工ROI记录XY/XZ/YZ二维几何
        self.roi_next_id = 1
        self.selection_mode = 'delete'     # delete / roi_rect / roi_smart
        self._pending_smart_gates = {}
        self.last_roi_keep_count = None
        self.import_info = {               # 导入状态：用于UI与导出元数据
            'file_size_bytes': 0,
            'file_size_mb': 0.0,
            'source_path': '',
            'source_sha256': '',
            'strategy': '--',
            'sampled': False,
            'sample_method_key': 'full',
            'extrema_preserved': True,
            'import_rows': 0,
            'display_limit': self.DISPLAY_POINT_LIMIT,
            'large_file_mode': self._bigfile_mode_label(),
            'sample_method': self._sample_method_label(),
            'grid_count': self.large_text_grid_count,
            'stride_n': self.large_text_stride_n,
            'height_matrix': False,
            'source_format': '--',
            'sampling_pitch_x_um': None,
            'sampling_pitch_y_um': None,
            'sampling_pitch_source': '--',
            'missing_points': 0,
            'bad_rows': 0,
            'z_source_field': '',
            'z_source_unit': '',
            'search_start_row': self.import_search_start_row,
            'notes': ''
        }
        # V3.5.1: 大文件策略不再占用左侧UI，改为右侧工具条按钮弹窗设置
        self.auto_sample_large_text = True
        self.large_text_threshold_mb = self.LARGE_TEXT_FILE_BYTES // (1024 * 1024)
        self.large_text_import_limit = self.LARGE_TEXT_IMPORT_LIMIT
        self.matrix_analysis_threshold = int(
            self.BIGFILE_MODE_PRESETS['standard']['matrix_analysis_threshold'])
        self.display_point_limit = self.DISPLAY_POINT_LIMIT
        # Recipe 可在未载入数据前导入；载入文件并完成列填充后自动应用
        self.pending_recipe = None

        # 变换缓存：避免每次框选都全量重算
        self._df_version = 0
        self._trans_cache_key = None
        self._trans_cache_data = None

        # Smart ROI runtime caches. These are intentionally not serialized into
        # Recipe files: topology belongs to one loaded dataset and a keep mask
        # belongs to one runtime ROI definition.
        self._smart_topology_cache = {}
        self._smart_roi_mask_cache = {}
        self._effective_roi_mask_cache_key = None
        self._effective_roi_mask_cache = None
        self.smart_roi_performance = {}

        # 多层计算寄存器：dict {'x','y','z','name','n'} 或 None
        self.data_base1 = None
        self.data_base2 = None
        self.data_stack = None
        self.gap_active_layer = None
        self.gap_result = None
        self.module_extension_registry = ModuleExtensionRegistry()
        self.module_descriptors = []
        self._extension_modules = []
        self._module_hosts = []
        self._extension_judgment_registry = {}

        # V3.8.0: 平行度分析寄存器。保存主页面当前已变换、滤波、删点后的参与拟合点。
        self.parallel_base = None
        self.parallel_measure = None
        self.parallel_result = None

        self.selectors = []
        self._task_thread = None
        self._task_worker = None
        self._task_controls = []
        self.setAcceptDrops(True)
        self.background_status.connect(self._show_status)
        self.init_ui()
        self._init_theme()
        self._install_shortcuts()

    def _apply_theme(self):
        """全局 QSS：只管视觉，不影响任何逻辑。objectName 驱动强调/危险/卡片样式。"""
        self.setStyleSheet("""
            QMainWindow { background: #eceff3; }
            #centralRoot { background: #eceff3; }
            #appBar { background: #ffffff; border-bottom: 1px solid #e7ebef; }
            #brandDot { background: #2f6db0; border-radius: 5px; }
            #appTitle { color: #1f2933; font-size: 15px; font-weight: bold; }
            #verPill { color: #2f6db0; background: #eaf1f9; border: 1px solid #d6e5f4;
                       border-radius: 9px; padding: 2px 8px; font-size: 11px; font-weight: bold; }
            QTabWidget::pane { border: 1px solid #e7ebef; background: #ffffff; border-radius: 8px; top: -1px; }
            QTabBar::tab { background: #eef1f4; color: #7a858f; padding: 8px 18px;
                           border: 1px solid #e3e7eb; border-bottom: none;
                           border-top-left-radius: 7px; border-top-right-radius: 7px; font-weight: bold; }
            QTabBar::tab:selected { background: #ffffff; color: #1f2933; }
            QScrollArea { border: none; background: #ffffff; }
            QGroupBox { border: 1px solid #eef1f4; border-radius: 8px; margin-top: 8px;
                        background: #ffffff; font-weight: bold; color: #46505a; }
            QGroupBox::title { subcontrol-origin: margin; left: 10px; padding: 0 4px; }
            QLabel { color: #2b333c; }
            QPushButton { background: #ffffff; border: 1px solid #dde2e7; border-radius: 7px;
                          padding: 7px 12px; color: #46505a; }
            QPushButton:hover { border-color: #2f6db0; color: #2f6db0; }
            QPushButton:disabled { color: #b6bdc4; border-color: #e9edf1; }
            QComboBox, QSpinBox, QDoubleSpinBox { border: 1px solid #d9dee3; border-radius: 6px;
                          padding: 4px 8px; background: #ffffff; color: #2b333c; min-height: 22px; }
            QComboBox:disabled, QSpinBox:disabled, QDoubleSpinBox:disabled { color: #b6bdc4; background: #f6f8fa; }
            #accentBtn { background: #2f6db0; border: none; color: #ffffff; font-weight: bold; }
            #accentBtn:hover { background: #285f9a; color: #ffffff; }
            #accentBtn:disabled { background: #aebfd4; }
            #accentSoftBtn { background: #eaf1f9; border: 1px solid #d2e2f3; color: #2f6db0; font-weight: bold; }
            #accentSoftBtn:hover { background: #dceaf7; color: #2f6db0; }
            #dangerBtn { background: #ffffff; border: 1px solid #ecc9c6; color: #b4453a; font-weight: bold; }
            #dangerBtn:hover { background: #fbf0ef; color: #b4453a; }
            #stepBadge { background: #eef2f6; color: #5b6672; border-radius: 5px; font-weight: bold; font-size: 11px; }
            #stepBadgeActive { background: #2f6db0; color: #ffffff; border-radius: 5px; font-weight: bold; font-size: 11px; }
            #stepTitle { color: #2b333c; font-weight: bold; font-size: 12px; }
            #stepLine { background: #eef1f4; }
            #resultsStrip { background: transparent; border: none; }
            #stripCaption { color: #5b6672; font-weight: bold; font-size: 11px; letter-spacing: 1px; }
            #stripEqn { color: #9aa4ae; font-family: 'Consolas','Microsoft YaHei'; font-size: 11px; }
            #metricCard { background: #f7f9fc; border: 1px solid #e6ebf1; border-radius: 12px; }
            #metricCardAccent { background: #eaf3fd; border: 1px solid #cbe0f4; border-radius: 12px; }
            #metricTitle { color: #7e8893; font-family: 'Microsoft YaHei UI'; font-size: 11px; font-weight: 600; }
            #metricTitleAccent { color: #2f6db0; font-family: 'Microsoft YaHei UI'; font-size: 11px; font-weight: 600; }
            #metricValue { color: #14202c; font-family: 'Consolas','Microsoft YaHei UI'; font-size: 20px; font-weight: bold; }
            #metricValueAccent { color: #2f6db0; font-family: 'Consolas','Microsoft YaHei UI'; font-size: 20px; font-weight: bold; }
            #metricUnit { color: #7e8893; font-size: 11px; }
            #plotCard { background: #ffffff; border: 1px solid #e9edf1; border-radius: 12px; }
            #plotDot { background: #2f6db0; border-radius: 4px; }
            #plotTitle { color: #2b333c; font-size: 12px; font-weight: bold; }
            #plotFocusButton { border: none; border-radius: 5px; background: transparent; padding: 2px; }
            #plotFocusButton:hover { background: #edf3f9; }
            #plotFocusButton:pressed { background: #dce8f4; }
            QComboBox::drop-down { subcontrol-origin: padding; subcontrol-position: center right;
                                   width: 20px; border: none; }
            QSpinBox::up-button, QDoubleSpinBox::up-button { subcontrol-origin: border;
                                    subcontrol-position: top right; width: 16px; border: none; }
            QSpinBox::down-button, QDoubleSpinBox::down-button { subcontrol-origin: border;
                                    subcontrol-position: bottom right; width: 16px; border: none; }
            #mutedNote { color: #6b7682; font-size: 12px; }
            #pipelineNote { color: #6b7682; font-family: 'Consolas','Microsoft YaHei'; font-size: 11px;
                            background: #f6f8fa; border: 1px solid #eef1f4; border-radius: 6px; padding: 5px 8px; }
            #sourceNote { color: #3a444e; font-size: 12px; font-weight: bold;
                          background: #f6f8fa; border: 1px solid #e9edf1; border-radius: 6px; padding: 6px 9px; }
            #poseTile { background: #ffffff; border: 1px solid #eaeef2; border-radius: 11px; }
            #poseTile:hover { border-color: #2f6db0; background: #f6faff; }
            #poseTileActive { background: #eaf1f9; border: 1px solid #cfe0f1; border-radius: 11px; }
            #poseTileActive:hover { background: #dceaf7; }
            #poseIcon { font-size: 16px; color: #55606b; background: transparent; }
            #poseLabel { font-size: 10px; color: #6b7682; background: transparent; }
            #poseTileActive #poseIcon { color: #2f6db0; }
            #poseTileActive #poseLabel { color: #2f6db0; }
            #winBtn { background: transparent; border: none; border-radius: 6px;
                      color: #5b6672; font-size: 14px; padding: 0; }
            #winBtn:hover { background: #eef2f6; color: #1f2933; }
            #winClose { background: transparent; border: none; border-radius: 6px;
                        color: #5b6672; font-size: 13px; padding: 0; }
            #winClose:hover { background: #e15b4d; color: #ffffff; }
        """)
        # 用自绘 chevron 图标替换 Windows 原生下拉/微调箭头，统一为细线 V 形
        down = self._make_arrow_png('down')
        up = self._make_arrow_png('up')
        if down and up:
            self.setStyleSheet(self.styleSheet() + (
                "QComboBox::down-arrow { image: url(%s); width: 11px; height: 11px; margin-right: 5px; }"
                "QSpinBox::up-arrow, QDoubleSpinBox::up-arrow { image: url(%s); width: 9px; height: 9px; }"
                "QSpinBox::down-arrow, QDoubleSpinBox::down-arrow { image: url(%s); width: 9px; height: 9px; }"
                "#topImport::menu-arrow { image: url(%s); width: 11px; height: 11px; }"
            ) % (down, up, down, down))

    @staticmethod
    def _make_arrow_png(direction='down', color='#8a949e', size=22):
        """生成一个细线 chevron(V形) PNG 并返回正斜杠路径，供 QSS image:url() 用。"""
        try:
            pm = QPixmap(size, size)
            pm.fill(Qt.GlobalColor.transparent)
            p = QPainter(pm)
            p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            pen = QPen(QColor(color))
            pen.setWidthF(size * 0.11)
            pen.setCapStyle(Qt.PenCapStyle.RoundCap)
            pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
            p.setPen(pen)
            pad = size * 0.30
            cx = size / 2.0
            if direction == 'down':
                a, b, c = QPointF(pad, size * 0.40), QPointF(cx, size * 0.62), QPointF(size - pad, size * 0.40)
            elif direction == 'right':
                a, b, c = QPointF(size * 0.40, pad), QPointF(size * 0.62, cx), QPointF(size * 0.40, size - pad)
            else:
                a, b, c = QPointF(pad, size * 0.60), QPointF(cx, size * 0.38), QPointF(size - pad, size * 0.60)
            p.drawLine(a, b)
            p.drawLine(b, c)
            p.end()
            path = os.path.join(tempfile.gettempdir(), f'sra_chevron_{direction}_{color.lstrip("#")}.png')
            pm.save(path)
            return path.replace('\\', '/')
        except Exception:
            return None

    def _chevron_icon(self, direction, color='#55606b'):
        cache = self.__dict__.setdefault('_chevron_icons', {})
        key = (direction, color)
        if key not in cache:
            path = self._make_arrow_png(direction, color=color)
            cache[key] = QIcon(path) if path else QIcon()
        return cache[key]

    def _set_disclosure(self, button, expanded):
        direction = 'down' if expanded else 'right'
        if self._chevron_icon(direction).isNull():
            button.setArrowType(Qt.ArrowType.DownArrow if expanded else Qt.ArrowType.RightArrow)
        else:
            bind_icon(button, lambda: self._chevron_icon(direction, icon_color('#55606b')))
            button.setIconSize(QSize(14, 14))

    def _add_shadow(self, widget, blur=22, dy=4, alpha=38):
        """给卡片挂柔和投影，营造模块化悬浮质感（理想车机 / Apple 风）。
        每个 widget 只能有一个 graphics effect，且父子不要同时挂以免重复渲染。"""
        eff = QGraphicsDropShadowEffect(widget)
        eff.setBlurRadius(blur)
        eff.setXOffset(0)
        eff.setYOffset(dy)
        eff.setColor(QColor(18, 28, 40, alpha))
        widget.setGraphicsEffect(eff)
        return widget

    def init_ui(self):
        self._apply_theme()
        self.setStyleSheet(self.styleSheet() + """
            QMainWindow, #centralRoot { background: #f2f1f0; }
            #themeButton { border: none; border-radius: 10px; background: transparent; padding: 0; }
            #themeButton:hover { background: #e9e8e7; }
            #themeButton::menu-indicator { image: none; width: 0; }
            QWidget { font-size: 14px; font-family: 'Microsoft YaHei UI'; }
            #appBar { background: #faf9f8; }
            #verPill { background: transparent; border: none; color: #626873; }
            QTabBar::tab { padding: 9px 14px; border: none; background: #efeeed; }
            QTabBar::tab:selected { background: #e0eaf4; color: #315e86; }
            QGroupBox { border: none; background: transparent; }
            #metricSurface { background: white; border: 1px solid #e4e3e2; border-radius: 14px; }
            #metricCard, #metricCardAccent { background: transparent; border: none; border-radius: 0; }
            #metricValue, #metricValueAccent { font-family: 'Microsoft YaHei UI'; font-size: 28px; font-weight: 700; }
            #metricValueAccent { color: #315f89; }
            #plotCard { border-radius: 14px; border: 1px solid #e6e5e4; }
            #poseTile { border-radius: 7px; background: #fafafa; }
            #accentBtn { background: #4779a6; }
            #stepBadge, #stepBadgeActive { background: transparent; color: #788390; }
            QTabBar::tab { min-width: 62px; }
            QTabWidget::pane { border: none; background: #f7f6f5; }
            QPushButton:checked { background: #dce8f3; color: #315e86; border-color: #bfd0df; }
            #metricSurface { padding: 4px; }
            #sourceNote, #pipelineNote { background: transparent; border: none; }
            #inspectorSection { background: #faf9f8; border: 1px solid #e9e7e5; border-radius: 12px; }
            QScrollArea, QScrollArea > QWidget > QWidget { background: #f2f1f0; }
            QTabBar::tab { min-width: 64px; padding: 8px 12px; border-radius: 8px; margin: 3px; }
            QTabBar::tab:selected { background: #4b7ca8; color: white; }
            QTabWidget::pane { background: transparent; }
            #stepTitle { font-size: 13px; color: #202830; }
            #appTitle { font-size: 17px; }
            #sectionToggle { border: none; background: transparent; padding: 3px 0; text-align: left; font-size: 14px; font-weight: 600; color: #202830; }
            QListWidget { border: 1px solid #e3e3e3; border-radius: 7px; background: #fdfcfb; outline: none; }
            QListWidget::item { padding: 7px 5px; border-bottom: 1px solid #eeedeb; }
            QListWidget::item:selected { background: #e2ecf5; color: #243b50; }
            #roiTool { padding: 7px 9px; }
            #roiTool:checked { background: #dce8f3; border: 1px solid #bcd1e4; color: #315e86; }
            #metricTitle, #metricTitleAccent { color: #343d48; font-size: 13px; font-weight: 400; }
            #metricCard { border-right: 1px solid #e6e5e4; }
            #plotTitle { font-size: 14px; }
            #poseLabel { font-size: 11px; }
            #sidebarCaption { font-size: 16px; font-weight: 600; color: #202830; padding-left: 6px; }
            #moduleRail { background: #f7f6f5; border-right: 1px solid #e6e5e3; }
            #moduleNav { border: none; border-left: 3px solid transparent; border-radius: 8px; padding: 8px 2px; color: #606974; font-size: 13px; font-weight: 600; }
            #moduleNav:checked { background: #e0edf8; color: #286b9f; border-left: 3px solid #3477ab; }
            #moduleNav:hover { background: #e9eef2; }
            #exportMenu { background: #4779a6; color: white; border: none; border-radius: 7px; padding: 5px 32px 5px 14px; font-weight: 600; }
            #exportMenu:hover { background: #39698f; }
            #exportMenu:disabled { background: #aebfd0; }
            #exportMenu::menu-indicator { subcontrol-origin: border; subcontrol-position: right center; right: 10px; width: 12px; height: 12px; }
            QGroupBox#layerCard { background: #faf9f8; border: 1px solid #e4e3e1; border-radius: 12px; margin-top: 20px; padding-top: 9px; }
            QGroupBox#layerCard::title { subcontrol-origin: margin; top: 0px; left: 12px; color: #28323c; font-weight: 600; }

            #sidebarToggle { background: transparent; border: none; border-radius: 6px; padding: 2px; }
            #sidebarToggle:hover { background: #e1e7ec; }
            #moduleTabBar::tab { font-size: 15px; font-weight: 600; padding: 10px 9px; }
            #workflowTabBar::tab { background: transparent; color: #7b838b; font-size: 13px; font-weight: 400; border-radius: 0; padding: 8px 9px; border-bottom: 2px solid transparent; margin-top: 7px; margin-bottom: 5px; }
            #workflowTabBar::tab:selected { background: transparent; color: #366d9c; font-weight: 600; border-bottom: 2px solid #4779a6; }
            #topImport { background: white; border: 1px solid #dde2e7; border-radius: 7px; padding: 3px 9px; color: #46505a; }
            #topImport::menu-button { border-left: 1px solid #e6e7e8; width: 17px; }
            #viewToolbar QPushButton { border: none; background: transparent; padding: 5px 12px; }
            #viewToolbar QPushButton:checked { background: #dce8f3; border-radius: 7px; }
            QComboBox, QSpinBox, QDoubleSpinBox { min-height: 20px; padding: 3px 7px; }

        """)
        self.setWindowFlag(Qt.WindowType.FramelessWindowHint, not self.use_system_frame)
        screen = QApplication.primaryScreen().availableGeometry() if QApplication.primaryScreen() else None
        min_w = min(1180, max(900, int(screen.width() * 0.78))) if screen else 1080
        min_h = min(700, max(620, int(screen.height() * 0.80))) if screen else 680
        self.setMinimumSize(min_w, min_h)
        central = QWidget()
        central.setObjectName("centralRoot")
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        # ---------- 顶部应用栏：标题 + 版本 + Recipe / 大文件策略 ----------
        appbar = QWidget()
        appbar.setObjectName("appBar")
        appbar.setFixedHeight(50)
        ab = QHBoxLayout(appbar)
        self.appbar_layout = ab
        ab.setContentsMargins(16, 0, 14, 0)
        ab.setSpacing(9)
        dot = QLabel()
        dot.setFixedSize(30, 30)
        icon_root = Path(getattr(sys, '_MEIPASS', Path(__file__).resolve().parent.parent))
        dot.setPixmap(QIcon(str(icon_root / 'assets' / 'SurfaceRxyZxyAnalyzer.png')).pixmap(30, 30))
        app_title = QLabel("面型与 Rxy 分析"); app_title.setObjectName("appTitle")
        ver_pill = QLabel(DISPLAY_VERSION); ver_pill.setObjectName("verPill")
        if BUILD_NUMBER:
            ver_pill.setToolTip(f"Build {BUILD_NUMBER} · {SOURCE_COMMIT[:12]}")
        self.btn_toggle_parameters = QPushButton()
        bind_icon(self.btn_toggle_parameters, lambda: workspace_icon("sidebar"))
        self.btn_toggle_parameters.setFixedSize(28, 28)
        self.btn_toggle_parameters.setObjectName("sidebarToggle")
        self.btn_toggle_parameters.setIconSize(QSize(21, 21))
        self.btn_toggle_parameters.setCheckable(True)
        self.btn_toggle_parameters.setToolTip("收起左侧参数区")
        self.btn_toggle_parameters.setAccessibleName("收起左侧参数区")
        self.btn_toggle_parameters.toggled.connect(self._set_parameters_collapsed)
        ab.addWidget(dot); ab.addWidget(app_title); ab.addWidget(ver_pill)
        self.header_source = QLabel("面型分析工作区")
        self.header_source.setObjectName("headerSource")
        self.header_source.setMinimumWidth(0)
        self.header_source.setMaximumWidth(300)
        self.header_source.setStyleSheet("color:#4d5660;padding-left:16px;")
        ab.addWidget(self.header_source)
        ab.addStretch()

        self.btn_import_recipe = QPushButton('Recipe')
        self.btn_import_recipe.setToolTip('选择一个单层 Recipe 直接应用。')
        bind_icon(self.btn_import_recipe, lambda: workspace_icon('recipe'))
        from .recipe_dialog import RecipeQuickMenu
        self.btn_import_recipe.setMenu(RecipeQuickMenu(self))

        self.btn_other = QPushButton('其他')
        other_menu = QMenu(self.btn_other)
        other_menu.addAction('判定规格…', self.open_judgment_spec_dialog)

        def show_extensions():
            from .extension_dialog import ExtensionDialog
            ExtensionDialog(self, module_registry=self.module_extension_registry).exec()

        other_menu.addAction('扩展管理…', show_extensions)
        self.btn_other.setMenu(other_menu)
        layout_short = {
            'point_table': 'XYZ', 'pixel_xy': 'Pixel XY',
            'height_matrix': 'Z矩阵', 'zygo_xyz': 'Zygo'
        }.get(self.input_layout_mode, 'XYZ')
        self.btn_bigfile_settings = QPushButton(f"导入策略 · {layout_short}")
        self.btn_bigfile_settings.setToolTip(
            "设置XYZ点表/Z矩阵/Zygo XYZ布局、超大文本预抽样、采样间距和显示上限。")
        self.btn_bigfile_settings.clicked.connect(self.show_bigfile_settings_dialog)
        self.btn_recent_files = QPushButton("最近文件")
        self.recent_files_menu = QMenu(self.btn_recent_files)
        self.btn_recent_files.setMenu(self.recent_files_menu)
        self._refresh_recent_files_menu()
        self.btn_system_frame = QPushButton("系统边框")
        self.btn_system_frame.setCheckable(True)
        self.btn_system_frame.setChecked(self.use_system_frame)
        self.btn_system_frame.setToolTip("使用 Windows 原生标题栏和窗口边框；修改后立即生效并自动记忆。")
        self.btn_system_frame.toggled.connect(self._set_system_frame_enabled)
        frame_action = other_menu.addAction('系统边框')
        frame_action.setCheckable(True)
        frame_action.setChecked(self.use_system_frame)
        frame_action.toggled.connect(self.btn_system_frame.setChecked)
        self.btn_system_frame.toggled.connect(frame_action.setChecked)
        other_menu.addSeparator()
        other_menu.addAction('检查更新…', self.check_for_updates)
        self.btn_system_frame.hide()
        for b in (self.btn_import_recipe, self.btn_other, self.btn_bigfile_settings,
                  self.btn_recent_files, self.btn_system_frame):
            b.setFixedHeight(30)
            ab.addWidget(b)

        # 窗口控制按钮（最小化 / 最大化-还原 / 关闭）
        ab.addSpacing(8)
        self.btn_win_min = QPushButton("–"); self.btn_win_min.setObjectName("winBtn")
        self.btn_win_max = QPushButton("□"); self.btn_win_max.setObjectName("winBtn")
        self.btn_win_close = QPushButton("✕"); self.btn_win_close.setObjectName("winClose")
        for b in (self.btn_win_min, self.btn_win_max, self.btn_win_close):
            b.setFixedSize(36, 28)
            b.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            ab.addWidget(b)
        self.btn_win_min.setAccessibleName("最小化窗口")
        self.btn_win_max.setAccessibleName("最大化或还原窗口")
        self.btn_win_close.setAccessibleName("关闭窗口")
        self.btn_win_min.clicked.connect(self.showMinimized)
        self.btn_win_max.clicked.connect(self._toggle_max_restore)
        self.btn_win_close.clicked.connect(self.close)

        self._appbar = appbar
        appbar.installEventFilter(self)
        root.addWidget(appbar)

        # Keep import provenance in the bottom bar, without a second top strip.
        self.lbl_import_status = ImportStatusLabel("导入状态: --")
        # Normal status widgets return automatically after temporary messages expire.
        self.statusBar().addWidget(self.lbl_import_status, 1)
        self.lbl_module_status = ImportStatusLabel("")
        self.statusBar().addWidget(self.lbl_module_status, 1)
        self.lbl_module_status.hide()
        self.statusBar().messageChanged.connect(lambda _message: self._sync_status_widgets())

        # ---------- 主体：左控制面板 | 右（结果条 + 工具条 + 四视图）----------
        body = QWidget()
        self._body = body
        body.setMouseTracking(True)
        body.installEventFilter(self)
        body_l = QHBoxLayout(body)
        body_l.setContentsMargins(12, 12, 12, 12)
        body_l.setSpacing(12)
        splitter = QSplitter(Qt.Orientation.Horizontal)

        self.sidebar_shell = QWidget()
        self.sidebar_shell.setMinimumWidth(280)
        self.sidebar_shell.setMaximumWidth(480)
        self.sidebar_layout = QVBoxLayout(self.sidebar_shell)
        self.sidebar_layout.setContentsMargins(0, 0, 0, 0)
        self.sidebar_layout.setSpacing(9)
        self.sidebar_header = QHBoxLayout()
        module_caption = QLabel("单层分析")
        self.module_caption = module_caption
        module_caption.setObjectName("sidebarCaption")
        self.sidebar_header.addWidget(module_caption)
        self.sidebar_header.addStretch()
        self.sidebar_header.addWidget(self.btn_toggle_parameters)
        self.sidebar_layout.addLayout(self.sidebar_header)
        self.tabs = WorkspaceTabs()
        self.tabs.tabBar().setObjectName("moduleTabBar")
        self.tabs.tabBar().hide()
        self.sidebar_layout.addWidget(self.tabs)
        self.tabs.setMinimumWidth(280)
        self.tabs.setMaximumWidth(480)
        tab_main = QWidget()
        self.setup_main_tab(tab_main)
        self.tabs.addTab(tab_main, "单层")
        tab_math = QWidget()
        self.setup_math_tab(tab_math)
        self.math_tab_index = self.tabs.addTab(tab_math, "膜厚")

        tab_parallel = QWidget()
        self.setup_parallel_tab(tab_parallel)
        self.parallel_tab_index = self.tabs.addTab(tab_parallel, "平行度")

        self.btn_export_report.setText("导出报告")
        export_menu = QMenu(self.btn_export_report)
        export_menu.addAction("导出测量报告图", self.export_report_image)
        export_menu.addAction("导出 CSV", self.save_file)
        self.btn_export_report.setMenu(export_menu)
        bind_icon(self.btn_export_report, lambda: workspace_icon('export', '#ffffff'))
        self.btn_export_report.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.btn_export_report.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self.btn_export_report.setIconSize(QSize(20, 20))
        self.btn_export_report.setObjectName('exportMenu')
        self.btn_export_report.setFixedHeight(36)
        self.btn_export_report.setMinimumWidth(156)
        export_menu.aboutToShow.connect(self._refresh_module_export_menu)
        ab.insertWidget(ab.count() - 4, self.btn_export_report)
        self.btn_save.setParent(self)
        self.btn_save.hide()
        self.top_import_button = QToolButton()
        self.top_import_button.setText("导入数据")
        self.top_import_button.setObjectName("topImport")
        self.top_import_button.setFixedHeight(34)
        self.top_import_button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.top_import_button.setPopupMode(QToolButton.ToolButtonPopupMode.MenuButtonPopup)
        self.top_import_button.setMenu(self.recent_files_menu)
        self.top_import_button.clicked.connect(self.load_file)
        bind_icon(self.top_import_button, lambda: workspace_icon('open'))
        ab.insertWidget(ab.count() - 5, self.top_import_button)

        right_main_panel = QWidget()
        right_layout = QVBoxLayout(right_main_panel)
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.setSpacing(4)
        right_layout.addWidget(self._build_results_strip())

        self.canvas = MultiViewCanvas(self)
        self.canvas.colorbarClicked.connect(lambda pos: self.cb_color_scale.open_popover(pos))
        self.xy_raster = XYRasterController(self)
        self._install_optical_tools()
        self.canvas.xy_mode.currentIndexChanged.connect(
            lambda _: self.xy_raster.set_mode(self.canvas.xy_mode.currentData()))
        self.canvas.btn_xy_filtered_toggle.clicked.connect(self._cycle_xy_filtered_display_mode)
        self.canvas.focusChanged.connect(self._on_plot_focus_changed)
        # MultiViewCanvas uses one FigureCanvas per view. Selection/context menus
        # stay 2D-only; 3D receives only the display reset handler.
        self._plot_click_cids = [
            ax.figure.canvas.mpl_connect('button_press_event', self.on_canvas_click)
            for ax in (self.canvas.ax_xy, self.canvas.ax_xz, self.canvas.ax_yz)
        ]
        self._plot_3d_reset_cid = self.canvas.ax3d.figure.canvas.mpl_connect(
            'button_press_event', self.on_3d_canvas_click)
        self._plot_3d_resize_cid = self.canvas.ax3d.figure.canvas.mpl_connect(
            'resize_event', self.on_3d_canvas_resize)
        self._plot_scroll_cids = [
            ax.figure.canvas.mpl_connect('scroll_event', self.on_canvas_scroll)
            for ax in (self.canvas.ax_xy, self.canvas.ax_xz,
                       self.canvas.ax_yz, self.canvas.ax3d)
        ]
        self._plot_hover_cids = [
            ax.figure.canvas.mpl_connect(
                'motion_notify_event', self.on_projection_hover)
            for ax in (self.canvas.ax_xy, self.canvas.ax_xz, self.canvas.ax_yz)
        ]
        self._plot_leave_cids = [
            ax.figure.canvas.mpl_connect('figure_leave_event',
                lambda event: self._clear_projection_hover(draw=True))
            for ax in (self.canvas.ax_xy, self.canvas.ax_xz, self.canvas.ax_yz)
        ]
        for ax in (self.canvas.ax_xy, self.canvas.ax_xz,
                   self.canvas.ax_yz, self.canvas.ax3d):
            tip = "滚轮缩放；双击恢复该视图原始大小"
            if ax is not self.canvas.ax3d:
                tip += "；按住 Ctrl 移到数据点可查看 XYZ"
            ax.figure.canvas.setToolTip(tip)
        right_layout.addWidget(self.canvas, 1)
        self.empty_state = EmptyStateOverlay(self.canvas)
        self.empty_state.open_requested.connect(self.load_file)

        self.right_stack = QStackedWidget()
        # Plot workspace fits the viewport; only the left editor scrolls.
        main_scroll = right_main_panel
        self.plot_workspace_panel = right_main_panel
        gap_panel = self._build_gap_right_panel()
        parallel_panel = self._build_parallel_right_panel()
        self.right_stack.addWidget(main_scroll)
        self.right_stack.addWidget(parallel_panel)
        self.right_stack.addWidget(gap_panel)
        self.module_descriptors = [
            {
                'key': 'single', 'label': '单层', 'caption': '单层分析',
                'export_label': '导出报告',
                'icon': lambda color: workspace_icon('surface', color),
                'sidebar': tab_main, 'panel': main_scroll,
                'panel_index': 0,
                'export_actions': lambda: (
                    ("导出单层报告图", self.export_report_image, self.last_metrics is not None),
                    ("导出单层 CSV", self.save_file, self.last_metrics is not None),
                    ("导出为组…", self.export_file_workspace, bool(self._workspace_files)),
                ),
                'status_text': lambda: '',
                'show_export_origin_action': True,
                'on_idle': None,
            },
            {
                'key': 'gap', 'label': '膜厚', 'caption': '膜厚分析',
                'export_label': '导出膜厚',
                'icon': lambda color: workspace_icon('layers', color),
                'sidebar': tab_math, 'panel': gap_panel,
                'panel_index': 2,
                'export_actions': lambda: (
                    ("载入膜厚结果到主控", self.load_gap_secondary, self.btn_export_gap_report.isEnabled()),
                    ("导出膜厚 CSV", self.export_gap_csv, self.btn_export_gap_csv.isEnabled()),
                ),
                'status_text': lambda: self._builtin_module_status('gap'),
                'show_export_origin_action': False,
                'on_idle': self._sync_gap_action_state,
            },
            {
                'key': 'parallel', 'label': '平行度', 'caption': '平行度分析',
                'export_label': '导出平行度',
                'icon': lambda color: workspace_icon('parallel', color),
                'sidebar': tab_parallel, 'panel': parallel_panel,
                'panel_index': 1,
                'export_actions': lambda: (
                    ("导出平行度报告图", self.export_parallel_report,
                     bool(getattr(self, 'parallel_result', None))),
                    ("导出平行度 CSV", self.export_parallel_csv,
                     bool(getattr(self, 'parallel_result', None))),
                ),
                'status_text': lambda: self._builtin_module_status('parallel'),
                'show_export_origin_action': False,
                'on_idle': None,
            },
        ]
        self.tabs.currentChanged.connect(self._on_tab_changed)

        splitter.addWidget(self.sidebar_shell)
        splitter.addWidget(self.right_stack)
        splitter.setSizes([300, 1228])
        splitter.setStretchFactor(1, 4)
        splitter.setChildrenCollapsible(False)
        self.main_splitter = splitter
        try:
            saved_width = int(self.settings.value('ui/parameter_width', 0))
            self._preferred_parameter_width = max(280,min(480,saved_width)) if saved_width else None
        except (TypeError,ValueError):
            self._preferred_parameter_width = None
        splitter.splitterMoved.connect(self._remember_parameter_width)
        QTimer.singleShot(0,self._apply_parameter_width)
        self.module_rail = QWidget()
        self.module_rail.setObjectName("moduleRail")
        self.module_rail.setFixedWidth(72)
        rail_layout = QVBoxLayout(self.module_rail)
        self.module_rail_layout = rail_layout
        rail_layout.setContentsMargins(4, 0, 4, 6)
        rail_layout.setSpacing(10)
        self.rail_header = QHBoxLayout()
        self.rail_header.setContentsMargins(0, 0, 0, 0)
        self.rail_header.addStretch()
        rail_layout.addLayout(self.rail_header)
        self.module_buttons = []
        for index, descriptor in enumerate(self.module_descriptors):
            button = QToolButton()
            button.setObjectName("moduleNav")
            button.setText(descriptor['label'])
            button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextUnderIcon)
            bind_icon(button, lambda module=descriptor: module['icon']('#606974'))
            button.setIconSize(QSize(24, 24))
            button.setCheckable(True)
            button.setAutoExclusive(True)
            button.setFixedSize(64, 76)
            button.clicked.connect(lambda checked=False, target=index: self.tabs.setCurrentIndex(target))
            rail_layout.addWidget(button)
            self.module_buttons.append(button)
        rail_layout.addStretch()
        rail_layout.addWidget(self._build_theme_button(), 0, Qt.AlignmentFlag.AlignHCenter)
        body_l.addWidget(self.module_rail)
        body_l.addWidget(splitter, 1)
        self._on_tab_changed(self.tabs.currentIndex())
        root.addWidget(body, 1)

        # 无边框窗口：用状态栏右下角缩放手柄实现拖拽缩放
        self.statusBar().setSizeGripEnabled(True)
        self.task_progress = QProgressBar()
        self.task_progress.setRange(0, 100)
        self.task_progress.setFixedWidth(210)
        self.task_progress.setVisible(False)
        self.btn_cancel_task = QPushButton("取消")
        self.btn_cancel_task.setFixedHeight(24)
        self.btn_cancel_task.setVisible(False)
        self.btn_cancel_task.clicked.connect(self._cancel_background_task)
        self.statusBar().addPermanentWidget(self.task_progress)
        self.statusBar().addPermanentWidget(self.btn_cancel_task)
        for button in (self.btn_win_min, self.btn_win_max, self.btn_win_close):
            button.setVisible(not self.use_system_frame)
        self._task_controls = [
            self.canvas.xy_mode, self.canvas.xy_resolution,
            self.btn_export_report, self.module_rail, self.top_import_button, self.btn_point_query, self.btn_open, self.btn_reset_all, self.btn_batch, self.btn_apply_map, self.btn_save,
            self.btn_calc_gap, self.btn_calc_parallel, self.btn_import_recipe, self.btn_other,
            self.btn_roi_mouse, self.cb_roi_shape, self.btn_roi_edit, self.btn_roi_precise, self.btn_rz, self.btn_height_flip, self.btn_del, self.btn_undo_del,
        ]
        for optional_control in (
                getattr(self, 'adjustment_panel', None),
                getattr(self, 'btn_auto_match_gap', None),
                getattr(self, 'btn_export_gap_csv', None),
                getattr(self, 'btn_export_gap_report', None),
                getattr(self, 'btn_set_gap_stack', None),
                getattr(self, 'btn_set_gap_base1', None),
                getattr(self, 'btn_set_gap_base2', None),
                getattr(self, 'btn_clear_gap_base2', None),
                getattr(self, 'btn_clear_gap_current', None),
                getattr(self, 'btn_gap_select_base1', None),
                getattr(self, 'btn_gap_select_base2', None),
                getattr(self, 'spin_tol', None),
                getattr(self, 'gap_match_canvas', None)):
            if optional_control is not None:
                self._task_controls.append(optional_control)
        self._load_module_extensions()
        self._on_tab_changed(self.tabs.currentIndex())
        # Size queries during toolbar construction can polish widgets before
        # their final parents and object names exist. Resolve the theme once
        # the complete widget tree is in place.
        self._task_controls.extend((self.btn_append_workspace, self._workspace_list, self._workspace_clear, self.btn_export_workspace))
        self._init_composite_actions()
        self.setStyleSheet(self.styleSheet())

    def _toggle_max_restore(self):
        if self.isMaximized():
            self.showNormal()
            self.btn_win_max.setText("□")
        else:
            self.showMaximized()
            self.btn_win_max.setText("❐")

    def _show_status(self, message, timeout=0):
        """Thread-safe status bar update used by background-capable mixins."""
        app = QApplication.instance()
        if app is not None and QThread.currentThread() is not app.thread():
            self.background_status.emit(str(message), int(timeout))
            return
        self.statusBar().showMessage(str(message), int(timeout))

    def _run_background_task(self, name, fn, on_success, on_error=None,
                             deliver_result_when_cancelled=False, on_cancel=None, on_progress=None,
                             *, timeout_s=None, task_kind='user'):
        """Run a cooperative task while exposing progress, elapsed time, timeout, and safe cancellation."""
        if self._window_destroyed or self._closing_after_task:
            return False
        if self._task_thread is not None:
            QMessageBox.information(self, "任务进行中", "请等待当前任务完成或先取消。")
            return False
        self._task_token += 1
        token = self._task_token
        started_at = time.monotonic()
        thread = QThread()
        worker = FunctionWorker(
            fn, deliver_result_when_cancelled=deliver_result_when_cancelled, timeout_s=timeout_s)
        worker.moveToThread(thread)
        self._task_thread = thread
        self._task_worker = worker
        self._task_kind = str(task_kind or 'user')
        self._task_name = str(name)
        self._task_started_at = started_at
        self._task_stage = '准备中'
        pair = (thread, worker)
        self._retaining_threads.add(pair)
        cleaned = [False]
        self._sync_history_actions()
        self.task_progress.setValue(0)
        self.task_progress.setFormat(f"{name} %p%")
        self.task_progress.setVisible(True)
        self.btn_cancel_task.setVisible(True)
        self.btn_cancel_task.setEnabled(True)
        for control in self._task_controls:
            control.setEnabled(False)

        def _is_live():
            return (not self._window_destroyed) and (self._task_token == token)

        def _handle_progress(value, message):
            if not _is_live():
                return
            self._task_stage = str(message or self._task_stage)
            self._on_task_progress(value, message)
            if on_progress is not None:
                on_progress(value, message)

        def _handle_success(result):
            if not _is_live() or self._closing_after_task:
                return
            if on_success is not None:
                on_success(result)

        def _handle_error(message):
            if not _is_live() or self._closing_after_task:
                return
            elapsed = time.monotonic() - started_at
            detail = f"{message}" if '耗时' in str(message) else f"{message}（耗时 {elapsed:.1f}s）"
            if on_error is not None:
                on_error(detail)
            else:
                QMessageBox.critical(self, f"{name}失败", detail)

        def _handle_cancel():
            if not _is_live():
                return
            elapsed = time.monotonic() - started_at
            if on_cancel is not None:
                on_cancel()
            else:
                self._show_status(f"{name}已取消（耗时 {elapsed:.1f}s）", 5000)

        def _cleanup_once():
            if cleaned[0]:
                return
            cleaned[0] = True
            self._retaining_threads.discard(pair)
            worker.deleteLater()
            thread.deleteLater()
            if not self._window_destroyed:
                self._finish_background_task(token)

        worker.progress.connect(_handle_progress)
        worker.succeeded.connect(_handle_success)
        worker.failed.connect(_handle_error)
        worker.cancelled.connect(_handle_cancel)
        worker.finished.connect(thread.quit)
        thread.finished.connect(_cleanup_once)
        thread.started.connect(worker.run)
        self._show_status(f"{name}正在执行，可在右下角查看进度或取消。")
        thread.start()
        return True

    def _on_task_progress(self, value, message):
        composite = getattr(self, '_composite_progress', None)
        if composite:
            _, label, bar, log = composite
            label.setText(str(message)); bar.setValue(int(value))
            if message and (not hasattr(self, '_last_composite_log') or self._last_composite_log != message):
                log.appendPlainText(str(message)); self._last_composite_log = message
        self.task_progress.setValue(max(0, min(100, int(value))))
        smart_progress = getattr(self, '_smart_progress', None)
        if smart_progress is not None and not smart_progress.finished_state:
            smart_progress.set_progress(value, message)
        dialog = getattr(self, '_import_dialog', None)
        if dialog is not None and not dialog.finished_state:
            dialog.set_progress(value, message)
        if message:
            elapsed = time.monotonic() - float(getattr(self, '_task_started_at', 0.0) or time.monotonic())
            text = str(message)
            if elapsed >= 0.5 and 's）' not in text and 's)' not in text:
                text = f"{text}（已耗时 {elapsed:.1f}s）"
            self._show_status(text)

    def _cancel_background_task(self):
        if self._task_worker is not None:
            # Set threading.Event directly from UI thread so cancellation is immediate.
            self._task_worker.cancel_event.set()
            self.btn_cancel_task.setEnabled(False)
            self._show_status("正在取消，请等待当前计算步骤结束。")

    def _finish_background_task(self, token=None):
        if token is not None and token != self._task_token:
            return
        self._task_thread = None
        self._task_worker = None
        self._task_kind = None
        self._task_name = ''
        self._task_stage = ''
        self.task_progress.setVisible(False)
        self.btn_cancel_task.setVisible(False)
        self.btn_cancel_task.setEnabled(True)
        for control in self._task_controls:
            control.setEnabled(True)
        for descriptor in self.module_descriptors:
            callback = descriptor.get('on_idle')
            if callback is not None:
                try:
                    callback()
                except Exception as exc:
                    self._show_status(f"{descriptor['label']} 模块状态更新失败：{exc}", 5000)
        self._refresh_composite_save_buttons()
        self._sync_status_widgets()
        if self._closing_after_task and not self._retaining_threads:
            self._pending_sigma_reanalysis = False
            self._finish_file_workspace_task()
            self._sync_history_actions()
            QTimer.singleShot(0, self.close)
            return
        if self._pending_sigma_reanalysis:
            QTimer.singleShot(0, self._resume_pending_sigma_analysis)

        self._finish_file_workspace_task()
        self._sync_history_actions()

    def _resume_pending_sigma_analysis(self):
        if self._task_thread is not None or not self._pending_sigma_reanalysis:
            return  # A later task cleanup will resume a still-pending request.
        self._pending_sigma_reanalysis = False
        self.update_analysis()

    def check_for_updates(self):
        from PyQt6.QtCore import QUrl
        from PyQt6.QtGui import QDesktopServices
        from .update_check import RELEASES_URL, check_stable_version
        from .workers import TaskCancelled

        if self._task_thread is not None:
            return

        def check(progress, cancelled):
            if cancelled.is_set():
                raise TaskCancelled()
            progress(25, '正在读取 GitHub 正式版信息…')
            return check_stable_version(self.APP_VERSION)

        def checked(result):
            available, version, url = result
            if not available:
                self._show_status(f'当前版本 {self.APP_VERSION}，GitHub 最新正式版 {version}。', 7000)
                QMessageBox.information(self, '检查更新',
                                        f'当前版本 {self.APP_VERSION}，GitHub 最新正式版 {version}。')
                return
            dialog = QMessageBox(QMessageBox.Icon.Information, '发现新版本',
                                 f'当前版本 {self.APP_VERSION}，最新正式版 {version}。',
                                 QMessageBox.StandardButton.Close, self)
            open_release = dialog.addButton('前往 Release 下载', QMessageBox.ButtonRole.ActionRole)
            dialog.exec()
            if dialog.clickedButton() is open_release and not QDesktopServices.openUrl(QUrl(url)):
                QMessageBox.warning(self, '无法打开浏览器', f'请在浏览器打开以下地址。\n{url}')

        def failed(message):
            dialog = QMessageBox(
                QMessageBox.Icon.Warning, '暂时无法检查更新',
                '程序无法连接 GitHub 查询正式版。可以在浏览器中查看版本并下载安装包。',
                QMessageBox.StandardButton.Close, self)
            dialog.setDetailedText(message)
            open_release = dialog.addButton('在浏览器查看版本', QMessageBox.ButtonRole.ActionRole)
            dialog.exec()
            if dialog.clickedButton() is open_release and not QDesktopServices.openUrl(QUrl(RELEASES_URL)):
                QMessageBox.warning(self, '无法打开浏览器', f'请在浏览器打开以下地址。\n{RELEASES_URL}')

        self._run_background_task('检查更新', check, checked, on_error=failed)

    def _set_system_frame_enabled(self, enabled):
        self.use_system_frame = bool(enabled)
        self.settings.setValue("use_system_frame", self.use_system_frame)
        was_visible = self.isVisible()
        self.setWindowFlag(Qt.WindowType.FramelessWindowHint, not self.use_system_frame)
        for button in (self.btn_win_min, self.btn_win_max, self.btn_win_close):
            button.setVisible(not self.use_system_frame)
        if was_visible:
            self.show()

    def _install_shortcuts(self):
        self.shortcut_open = QShortcut(QKeySequence.StandardKey.Open, self)
        self.shortcut_open.activated.connect(self.load_file)
        self.shortcut_save = QShortcut(QKeySequence.StandardKey.Save, self)
        self.shortcut_save.activated.connect(lambda: self.export_file_workspace())
        self.shortcut_reset = QShortcut(QKeySequence("Ctrl+R"), self)
        self.shortcut_reset.activated.connect(self.reset_all)
        self.shortcut_plot_restore = QShortcut(QKeySequence(Qt.Key.Key_Escape), self)
        self.shortcut_plot_restore.setEnabled(False)
        self._processing_keys = ProcessingKeys(self)
        for canvas in self.canvas._canvases:
            canvas.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        menu = self.btn_other.menu()
        menu.addSeparator()
        self.action_processing_undo = menu.addAction("撤销处理\tCtrl+Z", self.undo_processing)
        self.action_processing_redo = menu.addAction("重做处理\tCtrl+Y", self.redo_processing)
        menu.addAction("快捷键说明…", self._show_processing_shortcuts)
        self._sync_history_actions()

    def _sync_source_header(self, text):
        name = str(text).partition(":")[2].strip() or str(text)
        self.header_source.setToolTip(name)
        self.header_source.setText(self.header_source.fontMetrics().elidedText(
            name, Qt.TextElideMode.ElideMiddle, 280))

    def _sync_roi_tool_buttons(self):
        for button, index in self.roi_tool_buttons:
            button.setChecked(index == self.cb_roi_shape.currentIndex())

    def _sync_roi_region_list(self):
        if not hasattr(self, 'roi_region_list'):
            return
        self.roi_region_list.blockSignals(True)
        self.roi_region_list.clear()
        for index, roi in enumerate(self.roi_shapes):
            view = roi.get('view', 'XY')
            kind = 'Smart' if roi.get('type') == 'smart_face' else view + ' · ' + {'rect':'矩形','circle':'圆','point':'点','line':'线'}.get(roi.get('type'),'矩形')
            item = QListWidgetItem(f"{kind}    {roi.get('name', 'ROI')}")
            item.setToolTip(self.cb_roi_select.itemText(index))
            item.setData(Qt.ItemDataRole.UserRole, roi.get('id'))
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(Qt.CheckState.Checked if roi.get('enabled', True) else Qt.CheckState.Unchecked)
            self.roi_region_list.addItem(item)
        self.roi_region_list.setCurrentRow(self.cb_roi_select.currentIndex())
        self.roi_region_list.blockSignals(False)
        has_roi = bool(self.roi_shapes)
        self.btn_roi_delete.setEnabled(has_roi)
        self.btn_roi_clear.setEnabled(has_roi)

    def _on_roi_list_item_changed(self, item):
        index = self.cb_roi_select.findData(item.data(Qt.ItemDataRole.UserRole))
        if index < 0:
            return
        self.cb_roi_select.setCurrentIndex(index)
        requested = item.checkState() == Qt.CheckState.Checked
        roi = self.roi_shapes[index]
        if requested != bool(roi.get('enabled', True)):
            self.toggle_selected_roi()

    def _fit_all_plot_views(self):
        from types import SimpleNamespace
        for view, axis in (("3D", self.canvas.ax3d), ("XY", self.canvas.ax_xy),
                           ("XZ", self.canvas.ax_xz), ("YZ", self.canvas.ax_yz)):
            self._restore_plot_home_view(
                view, SimpleNamespace(inaxes=axis, canvas=axis.figure.canvas))

    def _restore_plot_grid(self):
        if hasattr(self, 'canvas') and self.canvas.focused_view is not None:
            self.canvas.set_focused_view(None)

    def _on_plot_focus_changed(self, view):
        for target, button in getattr(self, 'view_buttons', {}).items():
            button.setChecked(target == view)
        if hasattr(self, '_results_strip'):
            self._results_strip.setVisible(view is None)
        if view is None:
            self._show_status('已还原四视图', 2500)
        else:
            self._show_status(f'{view} 视图已放大；点击右上角按钮或按 Esc 还原', 3500)
        # XY uses its new canvas pixel size to rebuild only the display raster.
        if view in (None, 'XY') and hasattr(self, 'xy_raster'):
            QTimer.singleShot(0, self.xy_raster.request)

    def _remember_recent_file(self, path):
        path = str(Path(path).resolve())
        self.recent_files = [p for p in self.recent_files if p.casefold() != path.casefold()]
        self.recent_files.insert(0, path)
        self.recent_files = self.recent_files[:10]
        self.settings.setValue("recent_files", self.recent_files)
        self._refresh_recent_files_menu()

    def _refresh_recent_files_menu(self):
        if not hasattr(self, "recent_files_menu"):
            return
        self.recent_files_menu.clear()
        import_group = self.recent_files_menu.addAction('导入工作组…')
        import_group.triggered.connect(self.import_file_workspace)
        self.recent_files_menu.addSeparator()
        available = [p for p in self.recent_files if Path(p).is_file()]
        if not available:
            action = self.recent_files_menu.addAction("暂无最近文件")
            action.setEnabled(False)
            return
        for path in available:
            action = self.recent_files_menu.addAction(Path(path).name)
            action.setToolTip(path)
            action.triggered.connect(lambda checked=False, p=path: self.open_workspace_file(p))

    def dragEnterEvent(self, event):
        urls = event.mimeData().urls() if event.mimeData().hasUrls() else []
        if any(self._is_supported_drop_file(url.toLocalFile()) for url in urls):
            event.acceptProposedAction()
        else:
            event.ignore()

    def dropEvent(self, event):
        urls = event.mimeData().urls() if event.mimeData().hasUrls() else []
        paths = [url.toLocalFile() for url in urls if self._is_supported_drop_file(url.toLocalFile())]
        if paths and not self._workspace_busy():
            groups = [path for path in paths if Path(path).suffix.casefold() == '.zip']
            if groups and len(groups) != len(paths):
                self._show_status('请分开拖入工作组 ZIP 和测量文件。', 5000)
                event.ignore()
                return
            if groups:
                self.import_file_workspace(paths=groups)
            else:
                self.append_workspace_files(paths)
            event.acceptProposedAction()
        else:
            event.ignore()

    @staticmethod
    def _is_supported_drop_file(path):
        from .composite_recipe import supported_suffixes
        return Path(path).is_file() and Path(path).suffix.casefold() in (supported_suffixes() | {'.zip'})


    def _resize_edge_at(self, gpos):
        """根据全局光标位置判断是否贴近窗口边缘，返回组合 Qt.Edge 或 None。"""
        if self.isMaximized():
            return None
        p = self.mapFromGlobal(gpos)
        r = self.rect()
        dpi = self.logicalDpiX() or 96
        m = max(6, round(6 * dpi / 96.0))
        parts = []
        if p.x() <= m:
            parts.append(Qt.Edge.LeftEdge)
        elif p.x() >= r.width() - m:
            parts.append(Qt.Edge.RightEdge)
        if p.y() <= m:
            parts.append(Qt.Edge.TopEdge)
        elif p.y() >= r.height() - m:
            parts.append(Qt.Edge.BottomEdge)
        if not parts:
            return None
        edges = parts[0]
        for x in parts[1:]:
            edges |= x
        return edges

    @staticmethod
    def _cursor_for_edges(edges):
        L, R = Qt.Edge.LeftEdge, Qt.Edge.RightEdge
        T, B = Qt.Edge.TopEdge, Qt.Edge.BottomEdge
        if (bool(edges & L) and bool(edges & T)) or (bool(edges & R) and bool(edges & B)):
            return Qt.CursorShape.SizeFDiagCursor
        if (bool(edges & R) and bool(edges & T)) or (bool(edges & L) and bool(edges & B)):
            return Qt.CursorShape.SizeBDiagCursor
        if bool(edges & L) or bool(edges & R):
            return Qt.CursorShape.SizeHorCursor
        return Qt.CursorShape.SizeVerCursor

    def eventFilter(self, obj, event):
        """应用栏兼任标题栏：左键拖动移动窗口、双击最大化/还原；
        主体外缘 6px 作为缩放边，左键按下触发系统缩放（无边框窗口的边缘拉伸）。"""
        if (obj is getattr(self, '_appbar', None) and event.type() == QEvent.Type.Resize
                and hasattr(self, 'current_recipe_name')):
            self._set_recipe_identity(self.current_recipe_name)
        if obj is getattr(self, '_results_strip', None) and event.type() == QEvent.Type.Resize:
            self._layout_single_metric_cards()
            self.lbl_eqn.hide()
            self.lbl_surface_residual_metrics.hide()
        if obj is getattr(self, '_appbar', None) and not self.use_system_frame:
            et = event.type()
            if et == QEvent.Type.MouseButtonPress and event.button() == Qt.MouseButton.LeftButton:
                wh = self.windowHandle()
                if wh is not None:
                    wh.startSystemMove()
                    return True
            elif et == QEvent.Type.MouseButtonDblClick:
                self._toggle_max_restore()
                return True
        elif obj is getattr(self, '_body', None) and not self.use_system_frame:
            et = event.type()
            if et == QEvent.Type.MouseMove and not (event.buttons() & Qt.MouseButton.LeftButton):
                edges = self._resize_edge_at(event.globalPosition().toPoint())
                obj.setCursor(self._cursor_for_edges(edges) if edges else Qt.CursorShape.ArrowCursor)
            elif et == QEvent.Type.MouseButtonPress and event.button() == Qt.MouseButton.LeftButton:
                edges = self._resize_edge_at(event.globalPosition().toPoint())
                if edges is not None:
                    wh = self.windowHandle()
                    if wh is not None:
                        wh.startSystemResize(edges)
                        return True
        return super().eventFilter(obj, event)

    def _make_metric_card(self, title, value_label, accent=False):
        card = QFrame()
        card.setObjectName("metricCardAccent" if accent else "metricCard")
        v = QVBoxLayout(card)
        v.setContentsMargins(12, 9, 12, 9)
        v.setSpacing(4)
        t = QLabel(title)
        t.setWordWrap(True)
        t.setMinimumHeight(max(32, 2*t.fontMetrics().lineSpacing()))
        t.setObjectName("metricTitleAccent" if accent else "metricTitle")
        value_label.setObjectName("metricValueAccent" if accent else "metricValue")
        v.addWidget(t)
        v.addWidget(value_label)

        return card

    def _build_results_strip(self):
        strip = QFrame()
        strip.setObjectName("resultsStrip")
        outer = QVBoxLayout(strip)
        outer.setContentsMargins(6, 2, 6, 8)
        outer.setSpacing(8)
        head = QHBoxLayout()
        head.setSpacing(8)
        cap = QLabel("实时分析结果", strip)
        cap.setObjectName("stripCaption")
        self.lbl_eqn = QLabel("--", strip)
        self.lbl_eqn.setObjectName("stripEqn")
        self.view_buttons = {}
        for label, view in (("四视图", None), ("3D", "3D"), ("XY", "XY")):
            button = QPushButton(label)
            button.setCheckable(True)
            button.setChecked(view is None)
            self.view_buttons[view] = button
            bind_icon(button, lambda name='grid' if view is None else '3d' if view == '3D' else 'xy': workspace_icon(name))
            button.clicked.connect(lambda checked=False, target=view: self.canvas.reset_layout() if target is None else self.canvas.set_focused_view(target))
            head.addWidget(button)
        fit_button = QPushButton("适应窗口")
        fit_button.clicked.connect(self._fit_all_plot_views)
        bind_icon(fit_button, lambda: workspace_icon('fit'))
        head.addWidget(fit_button)
        self.btn_point_query = QPushButton("点查询")
        bind_icon(self.btn_point_query, lambda: workspace_icon('query'))
        self.btn_point_query.setCheckable(True)
        self.btn_point_query.setToolTip("开启后移到可见点查看 XYZ；关闭后可按住 Ctrl 临时查询。")
        self.btn_point_query.toggled.connect(lambda _: self._clear_projection_hover(draw=True))
        head.addWidget(self.btn_point_query)
        cap.hide()
        self.lbl_eqn.hide()
        self.cb_surface_display = NoWheelComboBox()
        self.cb_surface_display.addItem("原始 Z", "raw")
        self.cb_surface_display.addItem("一阶去倾斜残差", "residual_1")
        self.cb_surface_display.addItem("二阶去除后残差", "residual_2")
        self.cb_surface_display.addItem("三阶去除后残差", "residual_3")
        self.cb_surface_display.setFixedWidth(156)
        self.cb_surface_display.setToolTip(
            "切换右侧四幅图的显示面型。高阶残差仅用于显示、框选和独立诊断指标，\n"
            "顶部单层指标和判定使用当前显示面型；残差 PV 不再二次去平面。")
        self.cb_surface_display.currentIndexChanged.connect(self._on_surface_display_changed)
        self.lbl_surface_residual_metrics = SourceLabel("原始高度显示")
        self.lbl_surface_residual_metrics.setObjectName("mutedNote")
        self.lbl_surface_residual_metrics.setMaximumWidth(180)
        self.lbl_surface_residual_metrics.hide()
        head.addWidget(self.cb_surface_display)
        from .color_scale_widget import ColorScaleButton
        self.cb_color_scale = ColorScaleButton(self, allow_global=True, default_cmap='turbo')
        self.cb_color_scale.configChanged.connect(lambda _: self.update_plots_only(preserve_view=True))
        self.cb_color_scale.filteredDisplayModeChanged.connect(self.set_xy_filtered_display_mode)
        head.addWidget(self.cb_color_scale)
        if hasattr(self, 'canvas') and hasattr(self.canvas, 'btn_xy_filtered_toggle'):
            self.canvas.btn_xy_filtered_toggle.clicked.connect(self._cycle_xy_filtered_display_mode)
        cards = QGridLayout()
        cards.setSpacing(13)
        cards.setContentsMargins(4, 2, 4, 4)
        self.lbl_z = AdaptiveMetricLabel("--")
        self.lbl_pv = AdaptiveMetricLabel("--")
        self.lbl_ttv = AdaptiveMetricLabel("--")
        self.lbl_rx = AdaptiveMetricLabel("--")
        self.lbl_ry = AdaptiveMetricLabel("--")
        self.lbl_std3 = AdaptiveMetricLabel("--")
        self._metric_cards = [self._make_metric_card("Mean Z (mm)", self.lbl_z)]
        pv_card = self._make_metric_card("平面残差 PV (µm)", self.lbl_pv, accent=True)
        pv_card.setToolTip("相对最佳拟合平面的法向残差极差：仅去除整体高度和一阶倾斜，未去除二阶及以上曲率。")
        self._metric_cards += [pv_card,
            self._make_metric_card("TTV·Z极差 (µm)", self.lbl_ttv),
            self._make_metric_card("Rx (µrad)", self.lbl_rx),
            self._make_metric_card("Ry (µrad)", self.lbl_ry),
            self._make_metric_card('3σ (µm)', self.lbl_std3),
            self._make_judgment_card('single')]
        for i, card in enumerate(self._metric_cards):
            cards.addWidget(card,0,i)
        self._metric_grid = cards
        self._results_strip = strip
        self._single_cards = dict(zip(('mean_z','pv','ttv','rx','ry','std3'), self._metric_cards[:-1]))
        self._layout_single_metric_cards()
        strip.installEventFilter(self)
        metric_surface = QFrame()
        metric_surface.setObjectName("metricSurface")
        metric_surface.setLayout(cards)
        self._add_shadow(metric_surface, blur=16, dy=2, alpha=18)
        outer.addWidget(metric_surface)
        controls = []
        while head.count():
            controls.append(head.takeAt(0).widget())
        groups = []
        for subset in (controls[:3], controls[3:5], controls[5:]):
            group = QWidget()
            group_layout = QHBoxLayout(group)
            group_layout.setContentsMargins(0, 0, 0, 0)
            group_layout.setSpacing(4)
            for control in subset:
                group_layout.addWidget(control)
            groups.append(group)
        self.lbl_surface_residual_metrics.setMaximumWidth(16777215)
        self.lbl_surface_residual_metrics.setWordWrap(False)
        groups[2].layout().addWidget(self.lbl_surface_residual_metrics)
        groups[2].layout().addStretch(1)
        toolbar = ProjectionToolbar(groups)
        toolbar.setObjectName("viewToolbar")
        outer.addWidget(toolbar)
        return strip

    def _clear_result_labels(self):
        self._single_display_metrics = None
        self.lbl_std3.setText("--")
        self.lbl_std3.setToolTip("")
        if not hasattr(self, 'lbl_eqn'):
            return
        self.lbl_eqn.setText("--")
        self.lbl_eqn.setToolTip("")
        for lab in (self.lbl_z, self.lbl_pv, self.lbl_ttv, self.lbl_rx, self.lbl_ry):
            lab.setText("--")
            lab.setToolTip("")
        self._refresh_judgment('single', values={})
        if hasattr(self, 'lbl_surface_residual_metrics'):
            self.lbl_surface_residual_metrics.setText("暂无可用结果")
        if hasattr(self, 'canvas'):
            self.canvas.set_color_scale(None, 'Z (mm)')
            self.canvas.set_color_scale(None, 'Z (mm)',detail=True)

    def _step_header(self, num, text, hint=None, active=False):
        """编号分步标题：序号徽章 + 标题 + 可选提示 + 分隔线。"""
        row = QWidget()
        h = QHBoxLayout(row)
        h.setContentsMargins(0, 0, 0, 0)
        h.setSpacing(8)
        badge = QLabel(str(num))
        badge.setObjectName("stepBadgeActive" if active else "stepBadge")
        badge.setFixedSize(20, 20)
        badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
        title = QLabel(text)
        title.setObjectName("stepTitle")
        badge.hide()
        row.setProperty("sectionHeader", True)
        row.setProperty("sectionTitle", text)
        h.addWidget(title)
        if hint:
            hint_lbl = QLabel(hint)
            hint_lbl.setObjectName("mutedNote")
            h.addWidget(hint_lbl)
        line = QWidget()
        line.setObjectName("stepLine")
        line.setFixedHeight(1)
        line.hide()
        h.addStretch()
        return row

    def _pose_tile(self, icon, label, slot, active=False, tooltip=None):
        """姿态变换磁贴：线性图标在上、文字在下，方块卡片样式（对齐方案A）。"""
        btn = QPushButton()
        btn.setObjectName("poseTileActive" if active else "poseTile")
        btn.setFixedHeight(52)
        btn.setAccessibleName(label)
        btn.clicked.connect(slot)
        if tooltip:
            btn.setToolTip(tooltip)
        v = QVBoxLayout(btn)
        v.setContentsMargins(2, 5, 2, 5)
        v.setSpacing(1)
        ic = QLabel(); ic.setObjectName("poseIcon")
        bind_icon(ic, lambda key=icon: pose_pixmap(key), 'setPixmap')
        ic.setAlignment(Qt.AlignmentFlag.AlignCenter)
        tx = QLabel(label); tx.setObjectName("poseLabel")
        tx.setAlignment(Qt.AlignmentFlag.AlignCenter)
        for lab in (ic, tx):
            lab.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        v.addWidget(ic); v.addWidget(tx)

        return btn

    @staticmethod
    def _configure_left_scroll(scroll):
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)

    def _group_inspector_sections(self, page):
        """Give each existing parameter section one shared, softly framed surface."""
        layout = page.layout()
        items = []
        while layout.count():
            items.append(layout.takeAt(0))
        section_layout = None
        for item in items:
            widget = item.widget()
            if widget is not None and widget.property("sectionHeader"):
                section = QFrame()
                section.setObjectName("inspectorSection")
                shell = QVBoxLayout(section)
                shell.setSizeConstraint(QVBoxLayout.SizeConstraint.SetMinimumSize)
                shell.setContentsMargins(10, 8, 10, 10)
                shell.setSpacing(5)
                toggle = QToolButton()
                toggle.setObjectName("sectionToggle")
                toggle.setText(widget.property("sectionTitle"))
                toggle.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
                self._set_disclosure(toggle, True)
                toggle.setCheckable(True)
                toggle.setChecked(True)
                toggle.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
                content = QWidget()
                section_layout = QVBoxLayout(content)
                section_layout.setSizeConstraint(QVBoxLayout.SizeConstraint.SetMinimumSize)
                section_layout.setContentsMargins(0, 0, 0, 0)
                section_layout.setSpacing(7)
                if widget.property("sectionTitle") == "当前工作组":
                    self._workspace_fold = toggle
                    toggle.setChecked(False)
                    toggle.toggled.connect(self._update_workspace_heading)
                    self._update_workspace_heading(False)
                else:
                    toggle.toggled.connect(content.setVisible)
                    toggle.toggled.connect(lambda checked, button=toggle: self._set_disclosure(button, checked))
                shell.addWidget(toggle)
                shell.addWidget(content)
                widget.hide()
                widget.setParent(section)
                layout.addWidget(section)
                continue
            target = section_layout if section_layout is not None else layout
            if item.spacerItem() is not None:
                layout.addItem(item)
                section_layout = None
            elif widget is not None:
                target.addWidget(widget)
            elif item.layout() is not None:
                target.addLayout(item.layout())
        layout.setSizeConstraint(QVBoxLayout.SizeConstraint.SetMinimumSize)
        layout.setContentsMargins(3, 6, 3, 6)
        layout.setSpacing(8)

    def setup_main_tab(self, parent_widget):
        w = QWidget()
        ll = QVBoxLayout(w)
        ll.setContentsMargins(14, 12, 14, 12)
        ll.setSpacing(9)

        data_layout = ll
        ll.addWidget(self._step_header(0, "导入策略"))
        ll.addWidget(self.btn_bigfile_settings)

        # ---------- 1. 载入数据（批量处理紧邻）----------
        ll.addWidget(self._step_header(1, "当前工作组", active=True))
        file_layout = QHBoxLayout()
        file_layout.setSpacing(8)
        self.btn_open = QPushButton("打开文件")
        self.btn_open.setToolTip("选择文件替换当前项，保留组内其他文件。")
        self.btn_open.setFixedHeight(38)
        self.btn_open.clicked.connect(self.load_file)
        self.btn_reset_all = QPushButton("重置")
        self.btn_reset_all.setFixedHeight(38)
        self.btn_reset_all.setFixedWidth(92)
        self.btn_reset_all.clicked.connect(lambda: self.reset_all())
        self.btn_append_workspace = QPushButton('追加文件 ▾')
        self.btn_append_workspace.setFixedHeight(38)
        self.btn_append_workspace.clicked.connect(self.choose_workspace_files)
        file_layout.addWidget(self.btn_append_workspace)
        self.btn_export_workspace = QPushButton("导出组")
        self.btn_export_workspace.clicked.connect(self.export_file_workspace)
        file_layout.addWidget(self.btn_export_workspace)
        self._workspace_clear = QAction("清空列表", self)
        self._workspace_clear.triggered.connect(self.clear_file_workspace)
        clear = QToolButton()
        clear.setDefaultAction(self._workspace_clear)
        file_layout.addWidget(clear)
        self.btn_export_workspace.setEnabled(False)
        self._workspace_clear.setEnabled(False)
        ll.addLayout(file_layout)

        self.lbl_source = SourceLabel("当前数据: 未载入")
        self.lbl_source.textChanged.connect(self._sync_source_header)
        self.lbl_source.setObjectName("sourceNote")
        self.lbl_source.setWordWrap(False)

        ll.addWidget(self.lbl_source)
        ll.addWidget(self._make_file_workspace())

        self.btn_data_preview = QPushButton("数据预览与派生")
        self.btn_data_preview.setFixedHeight(34)
        self.btn_data_preview.setToolTip("查看分析输入、源文件和矩阵位置；用公式生成新 Z，保留源文件不变。")
        self.btn_data_preview.clicked.connect(self.open_data_preview)
        current_file_actions = QHBoxLayout()
        current_file_actions.addWidget(self.btn_open)
        current_file_actions.addWidget(self.btn_data_preview)
        ll.addLayout(current_file_actions)

        self.btn_batch = QPushButton("批量处理 · 多选文件 → 每个出报告图")
        self.btn_batch.setFixedHeight(34)
        self.btn_batch.setToolTip(
            "导入时可多选文件，沿用当前界面(或已导入Recipe)的列映射/单位/旋转/滤波设置逐个处理。\n"
            "每个文件输出一张含主页面全部信息(指标+四视图)的报告图 result_<原文件名>.png，\n"
            "并汇总生成 result_batch_summary.csv。要求所有文件为同一设备、同样列格式。\n"
            "建议先载入其中一个文件调好参数(或导入Recipe)，再点此批量处理。")
        self.btn_batch.clicked.connect(self.batch_process)
        ll.addWidget(self.btn_batch)

        # ---------- 2. 列映射与单位 ----------
        ll.addWidget(self._step_header(2, "列映射与单位"))
        map_group = QGroupBox()
        map_group.setFlat(True)
        ml = QGridLayout(map_group)
        ml.setContentsMargins(2, 2, 2, 2)
        ml.setHorizontalSpacing(8)
        ml.setVerticalSpacing(7)
        ml.setColumnStretch(1, 1)   # 列名下拉自适应拉伸；标签/单位列贴紧内容
        self.cb_x_col = NoWheelComboBox(); self.cb_y_col = NoWheelComboBox(); self.cb_z_col = NoWheelComboBox()
        self.cb_x_unit = NoWheelComboBox(); self.cb_x_unit.addItems(["mm", "µm", "nm"])
        self.cb_y_unit = NoWheelComboBox(); self.cb_y_unit.addItems(["mm", "µm", "nm"])
        self.cb_z_unit = NoWheelComboBox(); self.cb_z_unit.addItems(["mm", "µm", "nm"])
        for cb in (self.cb_x_col, self.cb_y_col, self.cb_z_col):
            cb.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        for cb in (self.cb_x_unit, self.cb_y_unit, self.cb_z_unit):
            cb.setFixedWidth(78)
        rlab = Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
        rows = [("X 列", self.cb_x_col, self.cb_x_unit),
                ("Y 列", self.cb_y_col, self.cb_y_unit),
                ("Z 列", self.cb_z_col, self.cb_z_unit)]
        for r, (name, col_cb, unit_cb) in enumerate(rows):
            ml.addWidget(QLabel(name), r, 0, rlab)
            ml.addWidget(col_cb, r, 1)
            ml.addWidget(QLabel("单位"), r, 2, rlab)
            ml.addWidget(unit_cb, r, 3)
        self.cb_z_unit.setCurrentText("µm")
        self.btn_apply_map = QPushButton("应用映射并解析数据")
        self.btn_apply_map.setObjectName("accentSoftBtn")
        self.btn_apply_map.setFixedHeight(33)
        self.btn_apply_map.clicked.connect(self.apply_mapping)
        ml.addWidget(self.btn_apply_map, 3, 0, 1, 4)
        ll.addWidget(map_group)

        self.btn_recent_files.hide()
        data_layout.addWidget(self._step_header(0, "批量与重置"))
        self.btn_batch.setText("批量处理")
        data_layout.addWidget(self.btn_batch)
        data_layout.addWidget(self.btn_reset_all)
        self.btn_reset_all.setText("重置工作区")
        self.btn_reset_all.setObjectName("dangerBtn")
        self.btn_reset_all.setMinimumWidth(0)
        self.btn_reset_all.setMaximumWidth(16777215)
        data_layout.addStretch()
        preprocess = QWidget()
        ll = QVBoxLayout(preprocess)
        ll.setContentsMargins(12, 12, 12, 12)
        ll.setSpacing(9)

        # ---------- 3. 姿态变换 ----------
        ll.addWidget(self._step_header(3, "姿态变换", hint="点击叠加"))
        trans_group = QGroupBox()
        trans_group.setFlat(True)
        tl = QVBoxLayout(trans_group)
        tl.setContentsMargins(2, 2, 2, 2)
        grid_trans = QGridLayout()
        grid_trans.setSpacing(6)
        # (图标, 文字, 槽, 是否高亮, tooltip) —— 4列磁贴
        tiles = [
            ("CW", "顺时针90°", self.add_cw90, False, "物料顺时针旋转90°：顶部点转到右侧"),
            ("CCW", "逆时针90°", self.add_ccw90, False, "物料逆时针旋转90°：顶部点转到左侧"),
            ("180", "旋转180°", self.add_rot180, False, "物料旋转180°"),
            ("RZ", "Rz 校正", self.open_rz_dialog, False, "输入任意角度或两点定向，校正物料的面内转角"),
            ("X/Y", "X-Y对调", self.add_swap, False, "X、Y 轴对调"),
            ("Y", "前后翻转", self.add_flipx, False, "厚度模式：Y 镜像，Z 保持不变"),
            ("X", "左右翻转", self.add_flipy, False, "厚度模式：X 镜像，Z 保持不变"),
            ("Z", "高度翻面", self.open_height_flip_menu, False, "面型高度：仅 Z 反向，或绕 X/Y 翻面；点击选择方式"),
            ("⊕", "平移归零", self.add_origin, False, "中心归零(0,0)：X,Y 包围盒中心对齐"),
            ("↶", "撤销", self.undo_transform, False, "撤销上一步姿态变换"),
        ]
        for i, (icon, name, func, active, tip) in enumerate(tiles):
            tile = self._pose_tile(icon, name, func, active, tip)
            if name == "平移归零": self.pose_origin_tile = tile
            if icon == "RZ": self.btn_rz = tile
            if icon == "Z": self.btn_height_flip = tile
            if i < 8:
                grid_trans.addWidget(tile, i // 4, i % 4)
            else:
                grid_trans.addWidget(tile, 2, (i - 8) * 2, 1, 2)
        for column in range(4): grid_trans.setColumnStretch(column, 1)
        tl.addLayout(grid_trans)
        self.lbl_pipeline = QLabel("变换路径: 原始状态")
        self.lbl_pipeline.setObjectName("pipelineNote")
        self.lbl_pipeline.setWordWrap(True)
        tl.addWidget(self.lbl_pipeline)
        ll.addWidget(trans_group)

        # ---------- 4. 异常点滤波 ----------
        ll.addWidget(self._step_header(4, "异常点滤波"))
        flt_group = QGroupBox()
        flt_group.setFlat(True)
        fl = QGridLayout(flt_group)
        fl.setSizeConstraint(QGridLayout.SizeConstraint.SetMinimumSize)
        fl.setContentsMargins(2, 2, 2, 2)
        fl.addWidget(QLabel("模式:"), 0, 0)
        self.cb_filter = NoWheelComboBox()
        self.cb_filter.addItems(["关闭", "MAD 全局鲁棒滤波", "局部中位数滤波",
                                 "迭代σ裁剪",
                                 "空间高斯低通"])
        self.cb_filter.setToolTip(
            "MAD全局: 对拟合残差做鲁棒3.5σ判定，适合零散毛刺。\n"
            "局部中位数: 每个点与其 k 个最近邻的残差中位数比较，偏离超过阈值判为异常。\n"
            "  同时启用全局残差兜底：点相对全局残差中位数超过同一阈值也会被剔除。\n"
            "  适合已知面型上限的场景（如已知面型≤5µm 则阈值设5）。\n"
            "  单个离群点不会误杀周围正常点；成簇/边缘大离群点由全局兜底拦截。\n"
            "迭代σ裁剪: 反复用最佳拟合平面残差的标准差σ裁掉 |残差-均值|>Nσ 的点并重拟合，\n"
            "  直到残差std收敛或无新增剔除(单调裁剪，只剔不回收)。\n"
            "  适合“基本是平面+少量毛刺”的工件；面有真实弧度时会削减PV，弧形面请优先用局部中位数。\n"
            "空间高斯低通: 在XY物理空间内平滑Z高频变化，保持原点数和孔洞，不生成补点；会直接改变量测Z。")
        fl.addWidget(self.cb_filter, 0, 1, 1, 3)
        self.lbl_k = QLabel("邻居数 k:")
        fl.addWidget(self.lbl_k, 1, 0)
        self.spin_k = NoWheelSpinBox(); self.spin_k.setRange(3, 200); self.spin_k.setValue(12)
        self.spin_k.setToolTip("邻域比较的最近邻数量，范围 3~200；常用 8~20，点云很密或坏点成片时可适当调大")
        fl.addWidget(self.spin_k, 1, 1)
        self.lbl_thresh = QLabel("阈值 (µm):")
        fl.addWidget(self.lbl_thresh, 1, 2)
        self.spin_thresh = NoWheelDoubleSpinBox()
        self.spin_thresh.setDecimals(2); self.spin_thresh.setRange(0.01, 10000.0)
        self.spin_thresh.setValue(5.00); self.spin_thresh.setSingleStep(0.5)
        self.spin_thresh.setToolTip("局部中位数模式的判异阈值，同时作为全局残差兜底阈值；建议设为已知面型/噪声上限")
        fl.addWidget(self.spin_thresh, 1, 3)
        self.lbl_sigma = QLabel("σ倍数 N:")
        fl.addWidget(self.lbl_sigma, 2, 0)
        self.spin_sigma = NoWheelDoubleSpinBox()
        self.spin_sigma.setDecimals(1); self.spin_sigma.setRange(1.0, 6.0)
        self.spin_sigma.setValue(3.0); self.spin_sigma.setSingleStep(0.5)
        self.spin_sigma.setToolTip("迭代σ裁剪的σ倍数，常用 3.0；越小裁剪越激进")
        fl.addWidget(self.spin_sigma, 2, 1)
        self.lbl_sigma_iter = QLabel("迭代上限:")
        fl.addWidget(self.lbl_sigma_iter, 2, 2)
        self.spin_sigma_iter = NoWheelSpinBox()
        self.spin_sigma_iter.setRange(1, 20); self.spin_sigma_iter.setValue(5)
        self.spin_sigma_iter.setToolTip("迭代σ裁剪的最大轮数，达到收敛会提前停止；常用 3~8")
        fl.addWidget(self.spin_sigma_iter, 2, 3)
        self.lbl_sigma_model = QLabel("残差基准:")
        self.lbl_sigma_model.setToolTip(
            "一阶/二阶/三阶仅决定迭代σ裁剪时用于识别异常点的趋势模型，"
            "不改变最终 Rx、Ry、PV、TTV、RMS、Mean Z 的量测定义。")
        fl.addWidget(self.lbl_sigma_model, 3, 0)
        self.cb_sigma_residual = NoWheelComboBox()
        self.cb_sigma_residual.addItem("一阶平面", "order1")
        self.cb_sigma_residual.addItem("二阶曲面", "order2")
        self.cb_sigma_residual.addItem("三阶曲面", "order3")
        self.cb_sigma_residual.addItem("跟随当前去残差阶数", "follow_detrend")
        self.cb_sigma_residual.setToolTip(
            "高阶模型仅用于识别异常点。三阶模型自由度更高，可能将部分缓慢变化解释为真实趋势；"
            "建议仅在已知存在三阶低频形貌时使用。")
        fl.addWidget(self.cb_sigma_residual, 3, 1, 1, 3)
        self.lbl_gaussian_sigma = QLabel("空间σ (mm):")
        self.lbl_gaussian_sigma.setToolTip(
            "高斯低通的物理空间标准差。有效作用半径约为3σ；数值越大，曲面越平滑，空间分辨率越低。")
        fl.addWidget(self.lbl_gaussian_sigma, 4, 0)
        self.spin_gaussian_sigma = NoWheelDoubleSpinBox()
        self.spin_gaussian_sigma.setDecimals(4)
        self.spin_gaussian_sigma.setRange(0.0001, 1000.0)
        self.spin_gaussian_sigma.setValue(0.0500)
        self.spin_gaussian_sigma.setSingleStep(0.0100)
        self.spin_gaussian_sigma.setSuffix(" mm")
        self.spin_gaussian_sigma.setToolTip(
            "建议从采样间距的1~2倍开始。滤波不会填孔；规则矩阵使用有效掩码归一化，点云使用3σ半径邻域。")
        fl.addWidget(self.spin_gaussian_sigma, 4, 1, 1, 3)
        # A single parameter pair per row keeps the narrow inspector readable.
        for row, label, control in (
                (1, self.lbl_k, self.spin_k),
                (2, self.lbl_thresh, self.spin_thresh),
                (3, self.lbl_sigma, self.spin_sigma),
                (4, self.lbl_sigma_iter, self.spin_sigma_iter),
                (5, self.lbl_sigma_model, self.cb_sigma_residual),
                (6, self.lbl_gaussian_sigma, self.spin_gaussian_sigma)):
            fl.removeWidget(label)
            fl.removeWidget(control)
            fl.addWidget(label, row, 0)
            fl.addWidget(control, row, 1, 1, 3)
        self.cb_filter.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.cb_filter.setMinimumContentsLength(10)
        self.lbl_filter_info = QLabel("滤波剔除: 0 点 | 手动删除: 0 点")
        self.lbl_filter_info.setObjectName("mutedNote")
        self.lbl_filter_info.setWordWrap(True)
        fl.addWidget(self.lbl_filter_info, 7, 0, 1, 4)
        self.cb_filter.currentIndexChanged.connect(self._on_filter_mode_changed)
        self.spin_k.valueChanged.connect(self._on_filter_param_changed)
        self.spin_thresh.valueChanged.connect(self._on_filter_param_changed)
        self.spin_sigma.valueChanged.connect(self._on_filter_param_changed)
        self.spin_sigma_iter.valueChanged.connect(self._on_filter_param_changed)
        self.cb_sigma_residual.currentIndexChanged.connect(self._on_filter_param_changed)
        self.spin_gaussian_sigma.valueChanged.connect(self._on_filter_param_changed)
        self._sync_filter_enabled()
        ll.addWidget(flt_group)

        ll.addStretch()
        roi_page = QWidget()
        ll = QVBoxLayout(roi_page)
        ll.setContentsMargins(12, 12, 12, 12)
        ll.setSpacing(9)

        # ---------- 5. ROI 区域 ----------
        ll.addWidget(self._step_header(5, "ROI 区域", hint="XY/XZ/YZ组合区域"))
        roi_group = QGroupBox()
        roi_group.setFlat(True)
        rg = QGridLayout(roi_group)
        rg.setContentsMargins(2, 2, 2, 2)
        rg.setHorizontalSpacing(8)
        rg.setVerticalSpacing(7)

        self.chk_roi_enable = QCheckBox("启用 ROI 分析")
        self.chk_roi_enable.setToolTip(
            "同一视图内人工ROI取并集，不同视图取交集；Smart ROI与人工ROI取交集。")
        self.chk_roi_enable.stateChanged.connect(self._on_roi_changed)
        rg.addWidget(self.chk_roi_enable, 0, 0, 1, 2)
        rg.setColumnStretch(1, 1)

        self.cb_roi_shape = NoWheelComboBox(roi_group)
        self.cb_roi_shape.addItems(["矩形 ROI", "智能抓面", "圆形 ROI", "点 ROI", "线 ROI"])
        self.cb_roi_shape.currentIndexChanged.connect(self._sync_roi_input_state)
        self.cb_roi_shape.setAccessibleName("创建区域类型")
        rg.setColumnMinimumWidth(0, 82)
        rg.addWidget(QLabel("创建区域"), 1, 0)
        rg.addWidget(self.cb_roi_shape, 1, 1)
        self.cb_roi_shape.setMinimumContentsLength(8)
        self.roi_tool_buttons = []

        self.btn_roi_mouse = QPushButton("开始框选 ROI")
        self.btn_roi_mouse.setCheckable(True)
        self.btn_roi_mouse.setObjectName("accentSoftBtn")
        self.btn_roi_mouse.clicked.connect(self.start_mouse_roi)
        rg.addWidget(self.btn_roi_mouse, 2, 0, 1, 2)

        self.cb_roi_select = NoWheelComboBox(roi_group)
        self.cb_roi_select.setMinimumContentsLength(12)
        self.cb_roi_select.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.cb_roi_select.hide()
        self.roi_region_list = QListWidget()
        self.roi_region_list.setItemDelegate(ROIRegionDelegate(self.roi_region_list))
        self.roi_region_list.setMinimumHeight(92)
        self.roi_region_list.setMaximumHeight(150)
        self.roi_region_list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.roi_region_list.setAccessibleName("区域列表，右侧开关启用区域，空格键切换")
        self.roi_region_list.currentRowChanged.connect(self.cb_roi_select.setCurrentIndex)
        self.roi_region_list.itemChanged.connect(self._on_roi_list_item_changed)
        rg.addWidget(QLabel("区域列表"), 3, 0, 1, 2)
        rg.addWidget(self.roi_region_list, 4, 0, 1, 2)

        roi_manage_row = QHBoxLayout()
        roi_manage_row.setSpacing(8)
        self.btn_roi_delete = QPushButton("删除当前")
        self.btn_roi_delete.setObjectName("dangerBtn")
        self.btn_roi_delete.clicked.connect(self.delete_selected_roi)
        self.btn_roi_clear = QPushButton("清空全部")
        self.btn_roi_clear.clicked.connect(self.clear_rois)
        roi_manage_row.addWidget(self.btn_roi_delete)
        roi_manage_row.addWidget(self.btn_roi_clear)
        rg.addLayout(roi_manage_row, 5, 0, 1, 2)

        self.lbl_roi_info = QLabel("ROI: 关闭 | 未定义")
        self.lbl_roi_info.setObjectName("mutedNote")
        self.lbl_roi_info.setWordWrap(True)
        rg.addWidget(self.lbl_roi_info, 6, 0, 1, 2)

        # Insert the collapsible image tools before the existing ROI list.
        items=[]
        for index in range(rg.count()):
            item=rg.itemAt(index);items.append((item.widget(),item.layout(),rg.getItemPosition(index)))
        for widget,sub,pos in reversed(items):
            row,col,rs,cs=pos
            if row>=3:
                if widget is not None:rg.removeWidget(widget);rg.addWidget(widget,row+1,col,rs,cs)
                elif sub is not None:rg.removeItem(sub);rg.addLayout(sub,row+1,col,rs,cs)
        self._install_image_location_tools(rg,3)
        self._install_roi_inspector(rg)
        self.chk_roi_advanced = QCheckBox("抓面参数")
        self.chk_roi_advanced.setToolTip("展开智能抓面的模式、容差及连通性参数。")
        self.chk_roi_advanced.stateChanged.connect(self._sync_roi_input_state)
        rg.addWidget(self.chk_roi_advanced, 9, 0, 1, 2)

        self.roi_advanced_widget = QWidget()
        adv = QGridLayout(self.roi_advanced_widget)
        adv.setContentsMargins(0, 0, 0, 0)
        adv.setHorizontalSpacing(6)
        adv.setVerticalSpacing(7)
        adv.setColumnMinimumWidth(0, 58)
        adv.setColumnStretch(0, 0)
        adv.setColumnStretch(1, 1)

        self.spin_roi_cx = NoWheelDoubleSpinBox(); self.spin_roi_cy = NoWheelDoubleSpinBox()
        self.spin_roi_w = NoWheelDoubleSpinBox(); self.spin_roi_h = NoWheelDoubleSpinBox()
        self.cb_smart_mode = NoWheelComboBox()
        self.cb_smart_sensitivity = NoWheelComboBox()
        self.spin_smart_tol = NoWheelDoubleSpinBox()
        self.spin_smart_dilate = NoWheelSpinBox()
        self.spin_smart_erode = NoWheelSpinBox()
        for sp in (self.spin_roi_cx, self.spin_roi_cy):
            sp.setDecimals(4); sp.setRange(-1e9, 1e9); sp.setSingleStep(0.1)
        for sp in (self.spin_roi_w, self.spin_roi_h):
            sp.setDecimals(4); sp.setRange(0.0001, 1e9); sp.setSingleStep(0.1); sp.setValue(1.0)
        self.spin_smart_tol.setDecimals(4)
        self.spin_smart_tol.setRange(0.0001, 1000.0)
        self.spin_smart_tol.setSingleStep(0.01)
        self.spin_smart_tol.setValue(0.02)
        self.spin_smart_tol.setToolTip("智能抓面容差，单位 mm。导入文件后会按当前 Z 分布给出推荐值。")
        self.cb_smart_mode.addItem("连续曲面抓取", "surface_following")
        self.cb_smart_mode.addItem("严格同平面抓取", "plane_residual")
        self.cb_smart_mode.setToolTip(
            "连续曲面抓取会跟随正常Bow/Warpage，并在台阶、侧壁、孔洞和突变处停止。\n"
            "严格同平面抓取使用种子附近的固定局部平面。")
        self.cb_smart_sensitivity.addItem("严格", "strict")
        self.cb_smart_sensitivity.addItem("标准", "standard")
        self.cb_smart_sensitivity.addItem("宽松", "loose")
        self.cb_smart_sensitivity.setCurrentIndex(1)
        self.cb_smart_sensitivity.setToolTip("控制连续曲面允许的局部残差、法向变化和邻接边长度；默认标准。")
        for sp in (self.spin_smart_dilate, self.spin_smart_erode):
            sp.setRange(0, 20)
            sp.setValue(0)
            sp.setEnabled(False)
            sp.setVisible(False)
            sp.setToolTip("V3.9.2 起不允许自动补洞/连缝，避免跨缝抓错面。")
        self.lbl_roi_cx = QLabel("中心X:")
        self.lbl_roi_cy = QLabel("中心Y:")
        adv.addWidget(self.lbl_roi_cx, 0, 0); adv.addWidget(self.spin_roi_cx, 0, 1)
        adv.addWidget(self.lbl_roi_cy, 1, 0); adv.addWidget(self.spin_roi_cy, 1, 1)
        self.lbl_roi_w = QLabel("宽度:")
        self.lbl_roi_h = QLabel("高度:")
        self.lbl_smart_mode = QLabel("抓面模式:")
        self.lbl_smart_sensitivity = QLabel("灵敏度:")
        self.lbl_smart_tol = QLabel("抓面容差:")
        self.lbl_smart_dilate = QLabel("抓面膨胀:")
        self.lbl_smart_erode = QLabel("抓面收缩:")
        self.lbl_smart_tol_hint = QLabel("推荐: --")
        self.lbl_smart_tol_hint.setObjectName("mutedNote")
        self.lbl_smart_dilate.setVisible(False)
        self.lbl_smart_erode.setVisible(False)
        for lab in (self.lbl_roi_cx, self.lbl_roi_cy, self.lbl_roi_w, self.lbl_roi_h,
                    self.lbl_smart_mode, self.lbl_smart_sensitivity, self.lbl_smart_tol):
            lab.setFixedWidth(58)
        adv.addWidget(self.lbl_roi_w, 2, 0); adv.addWidget(self.spin_roi_w, 2, 1)
        adv.addWidget(self.lbl_roi_h, 3, 0); adv.addWidget(self.spin_roi_h, 3, 1)
        adv.addWidget(self.lbl_smart_mode, 4, 0); adv.addWidget(self.cb_smart_mode, 4, 1)
        adv.addWidget(self.lbl_smart_sensitivity, 5, 0); adv.addWidget(self.cb_smart_sensitivity, 5, 1)
        adv.addWidget(self.lbl_smart_tol, 6, 0); adv.addWidget(self.spin_smart_tol, 6, 1)
        adv.addWidget(self.lbl_smart_tol_hint, 7, 0, 1, 2)
        self.btn_roi_add_input = QPushButton("添加输入ROI")
        self.btn_roi_add_input.setObjectName("accentSoftBtn")
        self.btn_roi_add_input.clicked.connect(self.add_roi_from_inputs)
        adv.addWidget(self.btn_roi_add_input, 9, 0, 1, 2)
        rg.addWidget(self.roi_advanced_widget, 10, 0, 1, 2)
        ll.addWidget(roi_group)
        self._sync_roi_input_state()
        self._refresh_roi_ui(update=False)

        # ---------- 底部操作：导出报告图(主) / 导出CSV / 删除框选(危险) ----------
        ll.addWidget(self._step_header(0, "手动删点"))
        self.btn_export_report = QToolButton()
        self.btn_export_report.setText("导出测量报告图")
        self.btn_export_report.setObjectName("accentBtn")
        self.btn_export_report.setFixedHeight(38)
        self.btn_export_report.setToolTip(
            "导出当前测量的报告图（与批量处理同款：主页面全部指标 + 四视图）。\n"
            "默认命名 Result_<导入文件名>_<时间>.png。")


        action_row = QHBoxLayout()
        action_row.setSpacing(8)
        self.btn_save = QPushButton("导出 CSV")
        self.btn_save.setObjectName("accentSoftBtn")
        self.btn_save.setFixedHeight(36)
        self.btn_save.clicked.connect(self.save_file)
        self.btn_del = QPushButton("删除已框选点")
        self.btn_del.setObjectName("dangerBtn")
        self.btn_del.setFixedHeight(36)
        self.btn_del.setFixedWidth(132)
        self.btn_del.clicked.connect(self.apply_manual_deletion)
        self.btn_undo_del = QPushButton("撤销删点")
        self.btn_undo_del.setObjectName("secondaryBtn")
        self.btn_undo_del.setFixedHeight(36)
        self.btn_undo_del.setFixedWidth(88)
        self.btn_undo_del.setToolTip("撤销最近一次已确认的手动框选删除；不会撤销姿态变换、滤波或ROI。")
        self.btn_undo_del.clicked.connect(self.undo_manual_deletion)

        action_row.addWidget(self.btn_undo_del)
        action_row.addWidget(self.btn_del)
        ll.addLayout(action_row)
        ll.addStretch()

        self.workflow_tabs = WorkspaceTabs()
        self.workflow_tabs.setObjectName("workflowTabs")
        self.workflow_tabs.tabBar().setObjectName("workflowTabBar")
        for page, title in ((w, "数据"), (preprocess, "预处理"), (roi_page, "ROI")):
            self._group_inspector_sections(page)
            page_scroll = QScrollArea()
            self._configure_left_scroll(page_scroll)
            page_scroll.setWidget(page)
            self.workflow_tabs.addTab(page_scroll, title)
        parent_widget.setLayout(QVBoxLayout())
        parent_widget.layout().addWidget(self.workflow_tabs)
        parent_widget.layout().setContentsMargins(0, 0, 0, 0)

    @staticmethod
    def _parameter_page():
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(5, 10, 5, 10)
        layout.setSpacing(12)
        return page, layout

    def _assemble_parameter_pages(self, parent_widget, pages):
        tabs = WorkspaceTabs()
        tabs.tabBar().setObjectName("workflowTabBar")
        for title, page in pages:
            page.layout().addStretch()
            scroll = QScrollArea()
            self._configure_left_scroll(scroll)
            scroll.setWidget(page)
            tabs.addTab(scroll, title)
        layout = QVBoxLayout(parent_widget)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(tabs)
        return tabs

    def setup_math_tab(self, parent_widget):
        scroll = QScrollArea()
        self._configure_left_scroll(scroll)
        w = QWidget()
        ll = QVBoxLayout(w)
        ll.setContentsMargins(14, 12, 14, 12)
        ll.setSpacing(7)

        data_page = w
        title = QLabel("数据层")
        title.setObjectName("stepTitle")
        ll.addWidget(title)

        guide_lbl = QLabel("胶厚 = 堆叠总成 − 单片 1 − 单片 2（可选）\n在配准页选择单片层并调整 XY 位置。")
        guide_lbl.setWordWrap(True)
        guide_lbl.setObjectName("mutedNote")
        ll.addWidget(guide_lbl)

        grp_stack = QGroupBox("1. 堆叠总成（固定基准 / 灰色）")
        gl_stack = QVBoxLayout(grp_stack)
        gl_stack.setContentsMargins(8, 6, 8, 7); gl_stack.setSpacing(4)
        self.lbl_stack_status = QLabel("尚未设置"); self.lbl_stack_status.setStyleSheet(self.SLOT_EMPTY_STYLE)
        self.lbl_stack_status.setWordWrap(True)
        row_stack = QHBoxLayout()
        btn_set_stack = self.btn_set_gap_stack = QPushButton("将当前数据设为【堆叠总成】"); btn_set_stack.setFixedHeight(32)
        btn_set_stack.setObjectName("accentSoftBtn")
        btn_set_stack.clicked.connect(lambda: self.set_memory_slot('stack'))
        btn_clear_stack = self.btn_clear_gap_stack = QPushButton("清除"); btn_clear_stack.setFixedHeight(32)
        btn_clear_stack.setEnabled(False)
        btn_clear_stack.clicked.connect(lambda: self.clear_memory_slot('stack'))
        row_stack.addWidget(btn_set_stack, 1); row_stack.addWidget(btn_clear_stack)
        gl_stack.addWidget(self.lbl_stack_status); gl_stack.addLayout(row_stack)
        ll.addWidget(grp_stack)

        grp_base1 = QGroupBox("2. 单片 1（蓝色 / 可拖动）")
        gl_base1 = QVBoxLayout(grp_base1)
        gl_base1.setContentsMargins(8, 6, 8, 7); gl_base1.setSpacing(4)
        self.lbl_base1_status = QLabel("尚未设置"); self.lbl_base1_status.setStyleSheet(self.SLOT_EMPTY_STYLE)
        self.lbl_base1_status.setWordWrap(True)
        row_base1 = QHBoxLayout()
        btn_set_base1 = self.btn_set_gap_base1 = QPushButton("设为【单片 1】"); btn_set_base1.setFixedHeight(32)
        btn_set_base1.setObjectName("accentSoftBtn")
        btn_set_base1.clicked.connect(lambda: self.set_memory_slot('base1'))
        self.btn_gap_select_base1 = QPushButton("选择 / 拖动")
        self.btn_gap_select_base1.setCheckable(True)
        self.btn_gap_select_base1.setFixedHeight(32)
        self.btn_gap_select_base1.clicked.connect(lambda: self.select_gap_layer('base1'))
        btn_clear_base1 = self.btn_clear_gap_base1 = QPushButton("清除"); btn_clear_base1.setFixedHeight(32)
        btn_clear_base1.setEnabled(False)
        btn_clear_base1.clicked.connect(lambda: self.clear_memory_slot('base1'))
        row_base1.addWidget(btn_set_base1, 1)
        row_base1.addWidget(self.btn_gap_select_base1)
        row_base1.addWidget(btn_clear_base1)
        gl_base1.addWidget(self.lbl_base1_status); gl_base1.addLayout(row_base1)
        ll.addWidget(grp_base1)

        grp_base2 = QGroupBox("3. 单片 2（紫色 / 可拖动）[选填]")
        gl_base2 = QVBoxLayout(grp_base2)
        gl_base2.setContentsMargins(8, 6, 8, 7); gl_base2.setSpacing(4)
        self.lbl_base2_status = QLabel("可选空置"); self.lbl_base2_status.setStyleSheet("color: #7f8c8d; font-weight: bold;")
        self.lbl_base2_status.setWordWrap(True)
        hl_b2 = QHBoxLayout()
        btn_set_base2 = self.btn_set_gap_base2 = QPushButton("设为【单片 2】"); btn_set_base2.setFixedHeight(32); btn_set_base2.clicked.connect(lambda: self.set_memory_slot('base2'))
        self.btn_gap_select_base2 = QPushButton("选择 / 拖动")
        self.btn_gap_select_base2.setCheckable(True)
        self.btn_gap_select_base2.setFixedHeight(32)
        self.btn_gap_select_base2.clicked.connect(lambda: self.select_gap_layer('base2'))
        btn_clear_base2 = self.btn_clear_gap_base2 = QPushButton("清除"); btn_clear_base2.setFixedHeight(32)
        btn_clear_base2.clicked.connect(lambda: self.clear_memory_slot('base2'))
        hl_b2.addWidget(btn_set_base2, 1); hl_b2.addWidget(self.btn_gap_select_base2); hl_b2.addWidget(btn_clear_base2)
        gl_base2.addWidget(self.lbl_base2_status); gl_base2.addLayout(hl_b2)
        ll.addWidget(grp_base2)

        registration_page, ll = self._parameter_page()
        ll.addWidget(QLabel("XY 配准"))
        registration_note = QLabel("在右侧画布选择单片层并拖动，或执行自动匹配。")
        registration_note.setWordWrap(True)
        registration_note.setObjectName("mutedNote")
        ll.addWidget(registration_note)
        hl_tol = QVBoxLayout()
        lbl_tol = QLabel("坐标对齐误差窗口 (mm):")
        lbl_tol.setStyleSheet("font-weight: bold; color: #2c3e50;")
        hl_tol.addWidget(lbl_tol)

        self.spin_tol = NoWheelDoubleSpinBox()
        self.spin_tol.setDecimals(3)
        self.spin_tol.setRange(0.001, 10.000)
        self.spin_tol.setSingleStep(0.01)
        self.spin_tol.setValue(0.050)
        self.spin_tol.setFixedHeight(32)
        self.spin_tol.setToolTip("按 XY 平面欧氏距离判断：sqrt(ΔX²+ΔY²) 不大于此值即为已对齐。")
        self.spin_tol.valueChanged.connect(self._on_gap_tolerance_changed)
        hl_tol.addWidget(self.spin_tol)
        ll.addLayout(hl_tol)

        self.btn_auto_match_gap = QPushButton("自动匹配（局部重叠精修）")
        self.btn_auto_match_gap.setObjectName("accentSoftBtn")
        self.btn_auto_match_gap.setFixedHeight(34)
        self.btn_auto_match_gap.setToolTip(
            "可选局部精修：只以当前人工偏移为初值，使用附近真实重叠点优化 X/Y 平移；"
            "孔洞和不重叠区域不参与拉动，不负责全局找位置。")
        self.btn_auto_match_gap.clicked.connect(self.auto_match_gap_layers)
        ll.addWidget(self.btn_auto_match_gap)
        self.lbl_gap_auto_feedback = QLabel("")
        self.lbl_gap_auto_feedback.setWordWrap(True)
        self.lbl_gap_auto_feedback.setStyleSheet("color: #64748b; font-size: 11px;")
        ll.addWidget(self.lbl_gap_auto_feedback)

        calculation_page, ll = self._parameter_page()
        ll.addWidget(QLabel("膜厚扣减与输出"))
        self.btn_calc_gap = QPushButton("容差匹配点云并计算胶厚")
        self.btn_calc_gap.setObjectName("accentBtn")
        self.btn_calc_gap.setFixedHeight(38)
        self.btn_calc_gap.clicked.connect(self.calculate_gap)
        ll.addWidget(self.btn_calc_gap)

        export_row = QHBoxLayout()
        export_row.setSpacing(8)
        self.btn_export_gap_csv = QPushButton("导出 CSV")
        self.btn_export_gap_csv.setFixedHeight(32)
        self.btn_export_gap_csv.clicked.connect(self.export_gap_csv)
        self.btn_export_gap_report = QPushButton("导出报告图")
        self.btn_export_gap_report.setFixedHeight(32)
        self.btn_export_gap_report.setText("载入结果到主控")
        self.btn_export_gap_report.clicked.connect(self.load_gap_secondary)
        export_row.addWidget(self.btn_export_gap_csv)
        export_row.addWidget(self.btn_export_gap_report)
        ll.addLayout(export_row)

        btn_clear_all = self.btn_clear_gap_current = QPushButton("清空当前")
        btn_clear_all.setFixedHeight(32)
        btn_clear_all.clicked.connect(self.clear_all_memory_slots)
        ll.addWidget(btn_clear_all)
        ll.addStretch()

        for group in (grp_stack, grp_base1, grp_base2):
            group.setObjectName("layerCard")
        for button in (btn_set_stack, btn_set_base1, btn_set_base2):
            button.setText("写入当前数据")
        row_base1.removeWidget(self.btn_gap_select_base1)
        registration_page.layout().insertWidget(1, self.btn_gap_select_base1)
        hl_b2.removeWidget(self.btn_gap_select_base2)
        registration_page.layout().insertWidget(2, self.btn_gap_select_base2)
        self.btn_gap_select_base1.setText("选择 / 拖动单片 1")
        self.btn_gap_select_base2.setText("选择 / 拖动单片 2")
        self.gap_parameter_tabs = self._assemble_parameter_pages(parent_widget, (
            ("数据层", data_page), ("配准", registration_page), ("计算与导出", calculation_page)))
        self._sync_gap_action_state()

    def _refresh_module_export_menu(self):
        menu = self.btn_export_report.menu()
        menu.clear()
        index = self.tabs.currentIndex()
        if not 0 <= index < len(self.module_descriptors):
            return
        descriptor = self.module_descriptors[index]
        try:
            actions = descriptor['export_actions']()
        except Exception as exc:
            self._show_status(f"{descriptor['label']} 导出菜单不可用：{exc}", 5000)
            actions = ()
        for label, callback, ready in actions:
            action = menu.addAction(label)
            action.triggered.connect(lambda checked=False, export=callback: export())
            action.setEnabled(ready and self._task_thread is None)
        if descriptor.get('show_export_origin_action', False):
            menu.addSeparator()
            origin_action = menu.addAction("导出坐标按有效扫描点集 XY 中心归零")
            origin_action.setToolTip(
                "导出时按完整有效扫描点集的 XY 包围盒中心归零；"
                "界面坐标、Rx/Ry/PV 不变")
            origin_action.setCheckable(True)
            origin_action.setChecked(self._export_origin_zero_active_points_enabled())
            origin_action.toggled.connect(self._set_export_origin_zero_active_points)

    def _module_status_text(self, index):
        if not 0 <= index < len(self.module_descriptors):
            return ""
        descriptor = self.module_descriptors[index]
        try:
            return descriptor['status_text']()
        except Exception:
            return f"{descriptor['label']} · 状态暂不可用"

    def _builtin_module_status(self, module):
        def state(record):
            return "已写入" if record is not None else "未设置"
        if module == 'gap':
            return (f"膜厚 · 堆叠总成 {state(getattr(self, 'data_stack', None))}"
                    f" · 单片 1 {state(getattr(self, 'data_base1', None))}"
                    f" · 单片 2 {state(getattr(self, 'data_base2', None))}（选填）")
        if module == 'parallel':
            return (f"平行度 · 基准面 {state(getattr(self, 'parallel_base', None))}"
                    f" · 测量面 {state(getattr(self, 'parallel_measure', None))}")
        return ""

    def _sync_status_widgets(self):
        if not hasattr(self, 'lbl_module_status') or not hasattr(self, 'tabs'):
            return
        message = bool(self.statusBar().currentMessage())
        module_text = self._module_status_text(self.tabs.currentIndex())
        self.lbl_module_status.setText(module_text)
        self.lbl_module_status.setVisible(not message and bool(module_text))
        self.lbl_import_status.setVisible(not message and not module_text)

    def _build_theme_button(self):
        from PyQt6.QtGui import QAction, QActionGroup
        from PyQt6.QtWidgets import QMenu
        button = QToolButton()
        button.setObjectName("themeButton")
        button.setFixedSize(64, 44)
        button.setIconSize(QSize(22, 22))
        button.setAccessibleName("界面主题")
        button.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        menu = QMenu(button)
        group = QActionGroup(menu)
        group.setExclusive(True)
        self.theme_actions = {}
        for mode in ui_theme.THEME_MODES:
            action = QAction(ui_theme.THEME_LABELS[mode], menu)
            action.setCheckable(True)
            action.triggered.connect(lambda checked=False, target=mode: self.set_theme_preference(target))
            group.addAction(action)
            menu.addAction(action)
            self.theme_actions[mode] = action
        button.setMenu(menu)
        self.btn_theme = button
        return button

    def _init_theme(self):
        manager = ui_theme.manager()
        manager.register(self)
        manager.changed.connect(self._on_theme_changed)
        self.set_theme_preference(self.settings.value(ui_theme.THEME_SETTINGS_KEY, "light"), persist=False)

    def set_theme_preference(self, preference, persist=True):
        """Switch between 浅色 / 深色 / 跟随系统 and remember the choice."""
        if preference not in ui_theme.THEME_MODES:
            preference = "light"
        if persist:
            self.settings.setValue(ui_theme.THEME_SETTINGS_KEY, preference)
        ui_theme.manager().set_preference(preference)
        self._on_theme_changed()

    def _on_theme_changed(self, *_):
        preference = ui_theme.manager().preference
        for mode, action in getattr(self, 'theme_actions', {}).items():
            action.setChecked(mode == preference)
        if hasattr(self, 'btn_theme'):
            bind_icon(self.btn_theme, lambda: workspace_icon('moon' if ui_theme.is_dark() else 'sun'))
            self.btn_theme.setToolTip(f"界面主题：{ui_theme.THEME_LABELS[preference]}")

    def _on_tab_changed(self, index):
        if not 0 <= index < len(self.module_descriptors):
            return
        descriptor = self.module_descriptors[index]
        for target, button in enumerate(getattr(self, 'module_buttons', [])):
            button.setChecked(target == index)
            module = self.module_descriptors[target]
            bind_icon(button, lambda item=module, selected=target:
                      item['icon']('#286b9f' if selected == self.tabs.currentIndex()
                                   else '#606974'))
        self.module_caption.setText(descriptor['caption'])
        if hasattr(self, 'btn_export_report'):
            self.btn_export_report.setText(descriptor['export_label'])
        if index != 0 and hasattr(self, 'canvas'):
            self.canvas.set_focused_view(None)
        if hasattr(self, 'right_stack'):
            self.right_stack.setCurrentIndex(descriptor['panel_index'])
        self._sync_status_widgets()

    def _append_module_rail_button(self, descriptor, index):
        button = QToolButton()
        button.setObjectName("moduleNav")
        button.setText(descriptor['label'])
        button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextUnderIcon)
        bind_icon(button, lambda item=descriptor: item['icon']('#606974'))
        button.setIconSize(QSize(24, 24))
        button.setCheckable(True)
        button.setAutoExclusive(True)
        button.setFixedSize(64, 76)
        button.clicked.connect(
            lambda checked=False, target=index: self.tabs.setCurrentIndex(target))
        self.module_rail_layout.insertWidget(1 + len(self.module_buttons), button)
        self.module_buttons.append(button)
        return button

    def _load_module_extensions(self):
        from .generic_fit import create_module
        entries = [dict(id='generic-plane-fit', name='通用三维拟合', status='ready', builtin=True)]
        entries += [entry for entry in self.module_extension_registry.entries()
                    if entry['id'] != 'generic-plane-fit']
        for entry in entries:
            if entry.get('status') != 'ready':
                continue
            host = ModuleHost(self, entry['id'])
            module = create_module(host) if entry.get('builtin') else self.module_extension_registry.load(entry, host)
            if module is None:
                continue
            sidebar_parent = QWidget()
            tab_index = None
            panel_index = None
            descriptor = None
            rail_button = None
            try:
                validate_module_object(module, entry)
                sidebar = module.build_sidebar(sidebar_parent)
                panel = module.build_panel()
                if not isinstance(sidebar, QWidget) or not isinstance(panel, QWidget):
                    raise ValueError("build_sidebar/build_panel 必须返回 QWidget")
                if not isinstance(module.icon('#606974'), QIcon):
                    raise ValueError("icon(color) 必须返回 QIcon")
                tab_index = self.tabs.addTab(sidebar, str(module.label))
                panel_index = self.right_stack.addWidget(panel)
                descriptor = {
                    'key': str(module.key),
                    'label': str(module.label),
                    'caption': str(module.caption),
                    'export_label': str(module.export_label),
                    'icon': module.icon,
                    'sidebar': sidebar,
                    'panel': panel,
                    'panel_index': panel_index,
                    'export_actions': module.export_actions,
                    'status_text': module.status_text,
                    'show_export_origin_action': bool(
                        getattr(module, 'uses_export_origin', False)),
                    'on_idle': module.on_idle,
                    'extension': module,
                    'builtin': bool(entry.get('builtin')),
                }
                if tab_index != len(self.module_descriptors):
                    raise RuntimeError("扩展模块导航顺序不一致")
                self.module_descriptors.append(descriptor)
                self._extension_modules.append(module)
                self._module_hosts.append(host)
                rail_button = self._append_module_rail_button(descriptor, tab_index)
            except Exception as exc:
                host.unregister_task_controls()
                self._unregister_extension_judgment(str(getattr(module, 'key', '')))
                if descriptor in self.module_descriptors:
                    self.module_descriptors.remove(descriptor)
                if module in self._extension_modules:
                    self._extension_modules.remove(module)
                if host in self._module_hosts:
                    self._module_hosts.remove(host)
                if tab_index is not None:
                    self.tabs.removeTab(tab_index)
                if panel_index is not None:
                    widget = self.right_stack.widget(panel_index)
                    self.right_stack.removeWidget(widget)
                    if widget is not None:
                        widget.deleteLater()
                if rail_button is not None:
                    if rail_button in self.module_buttons:
                        self.module_buttons.remove(rail_button)
                    self.module_rail_layout.removeWidget(rail_button)
                    rail_button.deleteLater()
                if entry.get('builtin'):
                    raise RuntimeError(f'内置通用三维拟合初始化失败：{exc}') from exc
                self.module_extension_registry.unload(entry)
                self.module_extension_registry.mark_error(entry, f"模块构建失败：{exc}")
                sidebar_parent.deleteLater()

    def setup_parallel_tab(self, parent_widget):
        scroll = QScrollArea()
        self._configure_left_scroll(scroll)
        w = QWidget()
        ll = QVBoxLayout(w)
        ll.setContentsMargins(14, 12, 14, 12)
        ll.setSpacing(10)

        data_page = w
        title = QLabel("基准面与测量面")
        title.setObjectName("stepTitle")
        title.hide()
        note = QLabel("从主页面已处理的当前数据写入，保留单位、旋转/翻转、滤波和手动删点结果。")
        note.setObjectName("mutedNote")
        note.setWordWrap(True)
        ll.addWidget(note)

        grp_ref = QGroupBox()
        grp_ref.setFlat(True)
        gl_ref = QVBoxLayout(grp_ref)
        gl_ref.setContentsMargins(2, 2, 2, 2)
        gl_ref.setSpacing(6)
        self.lbl_parallel_base_status = QLabel("尚未设置")
        self.lbl_parallel_base_status.setStyleSheet(self.SLOT_EMPTY_STYLE)
        self.lbl_parallel_base_status.setWordWrap(True)
        btn_ref = QPushButton("写入当前数据")
        btn_ref.setObjectName("accentSoftBtn")
        btn_ref.setFixedHeight(35)
        btn_ref.clicked.connect(lambda: self.set_parallel_surface('base'))
        gl_ref.addWidget(self.lbl_parallel_base_status)
        gl_ref.addWidget(btn_ref)
        ll.addWidget(grp_ref)

        grp_meas = QGroupBox()
        grp_meas.setFlat(True)
        gl_meas = QVBoxLayout(grp_meas)
        gl_meas.setContentsMargins(2, 2, 2, 2)
        gl_meas.setSpacing(6)
        self.lbl_parallel_measure_status = QLabel("尚未设置")
        self.lbl_parallel_measure_status.setStyleSheet(self.SLOT_EMPTY_STYLE)
        self.lbl_parallel_measure_status.setWordWrap(True)
        btn_meas = QPushButton("写入当前数据")
        btn_meas.setObjectName("accentSoftBtn")
        btn_meas.setFixedHeight(35)
        btn_meas.clicked.connect(lambda: self.set_parallel_surface('measure'))
        gl_meas.addWidget(self.lbl_parallel_measure_status)
        gl_meas.addWidget(btn_meas)
        ll.addWidget(grp_meas)

        calculation_page, ll = self._parameter_page()
        ll.addWidget(self._step_header(3, "计算与导出"))
        ops = QHBoxLayout()
        ops.setSpacing(8)
        btn_swap = QPushButton("交换")
        btn_swap.setFixedHeight(34)
        btn_swap.clicked.connect(self.swap_parallel_surfaces)
        btn_clear = QPushButton("清空")
        btn_clear.setFixedHeight(34)
        btn_clear.clicked.connect(self.clear_parallel_surfaces)
        ops.addWidget(btn_swap)
        ops.addWidget(btn_clear)
        ll.addLayout(ops)

        btn_calc = QPushButton("计算平行度")
        self.btn_calc_parallel = btn_calc
        btn_calc.setObjectName("accentBtn")
        btn_calc.setFixedHeight(40)
        btn_calc.clicked.connect(self.calculate_parallelism)
        ll.addWidget(btn_calc)

        rule_box = QFrame()
        rule_box.setObjectName("pipelineNote")
        gr = QVBoxLayout(rule_box)
        gr.setContentsMargins(8, 6, 8, 6)
        gr.setSpacing(4)
        for text in (
            "不做对应点相减；两个文件可为空间上不重叠的区域。",
            "分别拟合 Z = aX + bY + c，再计算 ΔRx / ΔRy = 测量面 - 基准面。",
            "台阶高度差按 VR 口径：在两面质心中点处分别代入拟合平面求 Z 后相减。",
            "大文件抽样沿用顶部“大文件策略”；平行度页不单独改变导入方式。"):
            lab = QLabel(text)
            lab.setObjectName("mutedNote")
            lab.setWordWrap(True)
            gr.addWidget(lab)
        ll.addWidget(rule_box)

        exp = QHBoxLayout()
        exp.setSpacing(8)
        btn_export = QPushButton("导出CSV")
        btn_export.setFixedHeight(34)
        btn_export.clicked.connect(self.export_parallel_csv)
        btn_report = QPushButton("导出报告图")
        btn_report.setFixedHeight(34)
        btn_report.clicked.connect(self.export_parallel_report)
        exp.addWidget(btn_export)
        exp.addWidget(btn_report)
        ll.addLayout(exp)

        btn_copy = QPushButton("复制结果")
        btn_copy.setFixedHeight(34)
        btn_copy.clicked.connect(self.copy_parallel_result)
        ll.addWidget(btn_copy)

        adjustment_page, ll = self._parameter_page()
        ll.addWidget(self._step_header(4, "装调计算"))
        btn_adjust = QPushButton("打开 N 点装调 / 垫片计算")
        btn_adjust.setObjectName("accentSoftBtn")
        btn_adjust.clicked.connect(lambda: self.parallel_pages.setCurrentIndex(1))
        ll.addWidget(btn_adjust)

        warn = QLabel("提示：基准面和测量面需使用同一物料坐标方向；若 X/Y 单位为 µm，需先在主页面选对单位。")
        warn.setWordWrap(True)
        warn.setStyleSheet("color: #9a3412; background: #fff7ed; border: 1px solid #fed7aa; border-radius: 8px; padding: 10px;")
        ll.addWidget(warn)
        ll.addStretch()

        grp_ref.setObjectName("layerCard")
        grp_ref.setTitle("基准面")
        grp_meas.setObjectName("layerCard")
        grp_meas.setTitle("测量面")
        self.parallel_parameter_tabs = self._assemble_parameter_pages(parent_widget, (
            ("数据面", data_page), ("计算与导出", calculation_page), ("装调", adjustment_page)))
        self.parallel_parameter_tabs.currentChanged.connect(
            lambda index: self.parallel_pages.setCurrentIndex(1 if index == 2 else 0))

    def _make_value_card(self, title, label, accent=False):
        return self._make_metric_card(title, label, accent=accent)

    def _build_gap_right_panel(self):
        panel = QWidget()
        outer = QVBoxLayout(panel)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(10)

        strip = QFrame()
        strip.setObjectName("metricSurface")
        sl = ResponsiveMetricLayout(strip)
        sl.setContentsMargins(10, 4, 10, 8)
        sl.setSpacing(12)
        self.lbl_gap_matched = AdaptiveMetricLabel("--")
        self.lbl_gap_unmatched = AdaptiveMetricLabel("--")
        self.lbl_gap_tolerance = AdaptiveMetricLabel("--")
        self.lbl_gap_reg_mean = AdaptiveMetricLabel("--")
        self.lbl_gap_state = AdaptiveMetricLabel("待计算")
        sl.addWidget(self._make_value_card("成功匹配点", self.lbl_gap_matched, accent=True), 1)
        sl.addWidget(self._make_value_card("未参与扣减点", self.lbl_gap_unmatched, accent=True), 1)
        self.gap_reg_mean_card = self._make_value_card("配准误差均值 (µm)", self.lbl_gap_reg_mean)
        sl.addWidget(self.gap_reg_mean_card, 1)
        sl.addWidget(self._make_value_card("容差窗口 (mm)", self.lbl_gap_tolerance), 1)
        sl.addWidget(self._make_value_card("状态", self.lbl_gap_state), 1)
        sl.addWidget(self._make_judgment_card('gap'), 1)
        self._add_shadow(strip, blur=16, dy=2, alpha=18)
        outer.addWidget(strip)

        card = QFrame()
        card.setObjectName("plotCard")
        cv = QVBoxLayout(card)
        cv.setContentsMargins(12, 10, 12, 10)
        cv.setSpacing(6)
        head = QLabel("多层胶厚 XY 配准")
        head.setObjectName("plotTitle")
        hint = QLabel("灰色堆叠总成固定不可选；蓝色单片 1、紫色单片 2 可分别选择并拖动。红点表示当前层在坐标误差窗口内已对齐的堆叠点。滚轮以鼠标位置缩放，双击恢复全图。")
        hint.setObjectName("mutedNote")
        hint.setWordWrap(True)
        cv.addWidget(head)
        cv.addWidget(hint)
        self.gap_match_canvas = GapMatchCanvas(self)
        self.gap_match_canvas.layer_moved.connect(self.on_gap_layer_moved)
        cv.addWidget(self.gap_match_canvas, 1)
        self._add_shadow(card, blur=20, dy=3, alpha=30)
        outer.addWidget(card, 1)
        return panel

    def _build_parallel_right_panel(self):
        panel = QWidget()
        panel.setMinimumHeight(620)
        outer = QVBoxLayout(panel)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(10)

        strip = QFrame()
        strip.setObjectName("metricSurface")
        sl = ResponsiveMetricLayout(strip)
        sl.setContentsMargins(10, 4, 10, 8)
        sl.setSpacing(12)
        self.lbl_par_drx = AdaptiveMetricLabel("--")
        self.lbl_par_dry = AdaptiveMetricLabel("--")
        self.lbl_par_angle = AdaptiveMetricLabel("--")
        self.lbl_par_step = AdaptiveMetricLabel("--")
        self.lbl_par_state = AdaptiveMetricLabel("待计算")
        sl.addWidget(self._make_value_card("平行度 ΔRx (µrad)", self.lbl_par_drx, accent=True), 1)
        sl.addWidget(self._make_value_card("平行度 ΔRy (µrad)", self.lbl_par_dry, accent=True), 1)
        sl.addWidget(self._make_value_card("合成夹角 (µrad)", self.lbl_par_angle), 1)
        sl.addWidget(self._make_value_card("台阶高度差 (mm)", self.lbl_par_step), 1)
        sl.addWidget(self._make_value_card("状态", self.lbl_par_state), 1)
        sl.addWidget(self._make_judgment_card('parallel'), 1)
        self._add_shadow(strip, blur=16, dy=2, alpha=18)
        outer.addWidget(strip)

        self.parallel_canvas = ParallelismCanvas(self)
        canvas_card = QFrame()
        canvas_card.setObjectName("plotCard")
        canvas_card.setMinimumHeight(340)
        cv = QVBoxLayout(canvas_card)
        cv.setContentsMargins(12, 10, 12, 10)
        cv.setSpacing(6)
        from .color_scale_widget import ColorScaleButton
        head_row = QHBoxLayout()
        head_row.setContentsMargins(0, 0, 0, 0)
        head_row.setSpacing(8)
        head = QLabel("基准面与测量面")
        head.setObjectName("plotTitle")
        self.parallel_color_scale = ColorScaleButton(self, allow_global=False, default_cmap='turbo')
        self.parallel_color_scale.configChanged.connect(lambda _: self._update_parallel_slot_labels())
        head_row.addWidget(head)
        head_row.addStretch(1)
        head_row.addWidget(QLabel("色标"))
        head_row.addWidget(self.parallel_color_scale)
        hint = QLabel("基准面和测量面分成两个 3D 图显示，点云按 Z 高度着色，并叠加半透明拟合面。")
        hint.setObjectName("mutedNote")
        hint.setWordWrap(True)
        cv.addLayout(head_row)
        cv.addWidget(hint)
        cv.addWidget(self.parallel_canvas, 1)
        self._add_shadow(canvas_card, blur=20, dy=3, alpha=30)
        outer.addWidget(canvas_card, 1)

        result_card = QFrame()
        result_card.setObjectName("plotCard")
        result_card.setMinimumHeight(245)
        rl = QVBoxLayout(result_card)
        rl.setContentsMargins(14, 12, 14, 12)
        rl.setSpacing(9)
        title = QLabel("平行度结果")
        title.setObjectName("plotTitle")
        rl.addWidget(title)

        grid = QGridLayout()
        grid.setHorizontalSpacing(16)
        grid.setVerticalSpacing(8)
        headers = ["指标", "基准面", "测量面", "差值"]
        for col, text in enumerate(headers):
            lab = QLabel(text)
            lab.setObjectName("mutedNote")
            grid.addWidget(lab, 0, col)
        self.parallel_result_labels = {}
        rows = [
            ('rx', "Rx (µrad)", True),
            ('ry', "Ry (µrad)", True),
            ('rms', "RMS (µm)", False),
            ('pv', "PV 法向 (µm)", False),
            ('ttv', "TTV Z极差 (µm)", False),
            ('mean_z', "平均 Z (mm)", False),
        ]
        for r, (key, name, has_delta) in enumerate(rows, start=1):
            grid.addWidget(QLabel(name), r, 0)
            base = QLabel("--")
            meas = QLabel("--")
            delta = QLabel("--")
            if has_delta:
                delta.setObjectName("metricTitleAccent")
            grid.addWidget(base, r, 1)
            grid.addWidget(meas, r, 2)
            grid.addWidget(delta, r, 3)
            self.parallel_result_labels[key] = (base, meas, delta)
        rl.addLayout(grid)

        self.lbl_par_eq_base = QLabel("基准面: --")
        self.lbl_par_eq_measure = QLabel("测量面: --")
        self.lbl_par_eq_note = QLabel("ΔRx = Rx测量 - Rx基准；ΔRy = Ry测量 - Ry基准")
        equations = QWidget()
        equations_layout = QVBoxLayout(equations)
        equations_layout.setContentsMargins(0, 0, 0, 0)
        for lab in (self.lbl_par_eq_base, self.lbl_par_eq_measure, self.lbl_par_eq_note):
            lab.setObjectName("mutedNote")
            lab.setWordWrap(True)
            equations_layout.addWidget(lab)
        equation_toggle = QPushButton("拟合方程与计算说明")
        equation_toggle.setCheckable(True)
        equation_toggle.toggled.connect(equations.setVisible)
        rl.addWidget(equation_toggle)
        rl.addWidget(equations)
        equations.hide()
        self._add_shadow(result_card, blur=20, dy=3, alpha=30)
        outer.addWidget(result_card, 1)

        scroll = QScrollArea()
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        scroll.setWidget(panel)
        from .adjustment_panel import AdjustmentPanel
        self.adjustment_panel = AdjustmentPanel(self)
        adjustment_scroll = QScrollArea()
        adjustment_scroll.setWidgetResizable(True)
        adjustment_scroll.setWidget(self.adjustment_panel)
        self.parallel_pages = QTabWidget()
        self.parallel_pages.addTab(scroll, '平行度结果')
        self.parallel_pages.addTab(adjustment_scroll, '装调计算')
        self.parallel_pages.tabBar().hide()
        return self.parallel_pages

    def undo_transform(self):
        if self.transform_pipeline:
            action = self.transform_pipeline[-1]
            try:
                self._undo_rz_follow(action)
            except ValueError as exc:
                QMessageBox.warning(self, '无法撤销旋转', str(exc)); return
            self.transform_pipeline.pop()
            self._invalidate_smart_roi_runtime_cache(
                topology=True, masks=True, reason='撤销姿态变换')
            self.update_analysis()
            self._show_status(f"已撤销操作: {action}", 3000)
        else:
            QMessageBox.information(self, "提示", "已经退回原始状态，没有可以撤销的操作了。")

    def _append_transform(self, action):
        self.transform_pipeline.append(action)
        self._invalidate_smart_roi_runtime_cache(
            topology=True, masks=True, reason=f'姿态变换: {action}')
        self.update_analysis()

    def add_cw90(self): self._append_transform("CW90")

    def add_ccw90(self): self._append_transform("CCW90")

    def add_rot180(self): self._append_transform("ROT180")

    def add_swap(self): self._append_transform("SWAP")

    def add_flipx(self): self._append_transform("FLIPX")

    def add_flipy(self): self._append_transform("FLIPY")

    def add_origin(self): self._append_transform("ORIGIN(0,0)")

    def reset_all(self, confirm=True, *, clear_optical=True):
        if self.df_raw is None:
            return
        changed = bool(
            self.transform_pipeline
            or (self.manual_mask is not None and not np.all(self.manual_mask))
            or self.cb_filter.currentIndex() != 0
            or self.display_surface_mode != 'raw'
            or self.roi_enabled
            or self.roi_shapes
        )
        if confirm and changed and QMessageBox.question(
                self, "确认重置",
                "将清除当前姿态变换、滤波、ROI 和手动删点结果，并恢复原始显示。是否继续？",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
                QMessageBox.StandardButton.Cancel) != QMessageBox.StandardButton.Yes:
            return
        if clear_optical:
            self.optical_overlay = None
            self.optical_options = self._default_optical_options()
            self._sync_optical_controls()
        self.transform_pipeline = []
        self._invalidate_smart_roi_runtime_cache(
            topology=True, masks=True, reason='全部重置')
        self.manual_mask = np.ones(len(self.df_raw), dtype=bool)
        self.temp_selected_mask = np.zeros(len(self.df_raw), dtype=bool)
        self.manual_delete_operations = []
        self._manual_delete_mask_history = []
        self.pending_delete_operation = None
        self.current_coeffs = None
        self.high_order_models = {}
        self.cb_filter.blockSignals(True)
        self.cb_filter.setCurrentIndex(0)
        self.cb_filter.blockSignals(False)
        self.cb_surface_display.blockSignals(True)
        self.cb_surface_display.setCurrentIndex(0)
        self.cb_surface_display.blockSignals(False)
        self.display_surface_mode = 'raw'
        self.display_detrended = False
        self._update_surface_display_metrics()
        self.clear_rois(update=False)
        self.canvas.ax3d.view_init(elev=DEFAULT_3D_ELEVATION, azim=DEFAULT_3D_AZIMUTH)
        self.update_analysis()
        self._history_clear_current()
        self._show_status("系统已完全重置（滤波已关闭，显示已恢复原始Z）", 3000)

    def get_final_transformed_data(self, df):
        """对当前 df 应用 transform_pipeline，结果带缓存。"""
        key = (self._df_version, tuple(self.transform_pipeline))
        if self._trans_cache_key == key:
            return self._trans_cache_data

        from .pose_operations import evaluate_pose
        x, y, z, matrix = evaluate_pose(
            df['X'].values, df['Y'].values, df['Z'].values, self.transform_pipeline, return_affine=True)
        self._optical_pose_key = (id(df), self._df_version, tuple(self.transform_pipeline))
        self._optical_pose_matrix = matrix

        self._trans_cache_key = key
        self._trans_cache_data = (x, y, z)
        return x, y, z

    def _update_pipeline_label(self):
        action_names = {
            "FLIPZ": "高度Z反向（Z=−Z）",
            "TURNOVER_X": "绕X翻面（Y镜像，Z反向）",
            "TURNOVER_Y": "绕Y翻面（X镜像，Z反向）",
            "CW90": "物料顺时针90°",
            "CCW90": "物料逆时针90°",
            "ROT180": "物料旋转180°",
            "SWAP": "X-Y轴对调",
            "FLIPX": "X轴翻转(前后)",
            "FLIPY": "Y轴翻转(左右)",
            "ORIGIN(0,0)": "中心归零(0,0)",
        }
        t = "原始状态"
        if self.transform_pipeline:
            t += " -> " + " -> ".join((f"Rz校正({float(a[3:].split(chr(44))[0]):+.4f}°)" if a.startswith("RZ(") else "双 Mark 建系" if a.startswith("MARK2D(") else action_names.get(a, a)) for a in self.transform_pipeline)
        self.lbl_pipeline.setText(f"变换路径: {t}")
        if hasattr(self, 'pose_origin_tile'):
            active = "ORIGIN(0,0)" in self.transform_pipeline
            self.pose_origin_tile.setObjectName("poseTileActive" if active else "poseTile")
            self.pose_origin_tile.style().unpolish(self.pose_origin_tile)
            self.pose_origin_tile.style().polish(self.pose_origin_tile)

    def _on_filter_param_changed(self):
        # 局部中位数、迭代σ裁剪和空间高斯模式下参数变化需要重算。
        if self.cb_filter.currentIndex() in (2, 3, 4):
            self._sigma_async_result = None
            self._spatial_async_result = None
            self.update_analysis()

    def _sync_filter_enabled(self):
        """按当前滤波模式启用/禁用对应参数控件，避免误以为某参数对当前模式生效。"""
        m = self.cb_filter.currentIndex()
        local_on = (m == 2)
        sigma_on = (m == 3)
        gaussian_on = (m == 4)
        for w in (self.lbl_k, self.spin_k, self.lbl_thresh, self.spin_thresh):
            w.setEnabled(local_on)
            w.setVisible(local_on)
        for w in (self.lbl_sigma, self.spin_sigma, self.lbl_sigma_iter, self.spin_sigma_iter,
                  self.lbl_sigma_model, self.cb_sigma_residual):
            w.setEnabled(sigma_on)
            w.setVisible(sigma_on)
        for w in (self.lbl_gaussian_sigma, self.spin_gaussian_sigma):
            w.setEnabled(gaussian_on)
            w.setVisible(gaussian_on)

    def _current_detrend_order(self):
        mode = str(getattr(self, 'display_surface_mode', 'raw'))
        if mode.startswith('residual_'):
            try:
                return max(1, min(3, int(mode.rsplit('_', 1)[1])))
            except (ValueError, IndexError):
                pass
        return 1

    def _on_filter_mode_changed(self):
        self._sigma_async_result = None
        self._spatial_async_result = None
        self._sync_filter_enabled()
        self.update_analysis()

    def _on_surface_display_changed(self):
        mode = str(self.cb_surface_display.currentData() or 'raw')
        if mode != 'raw':
            try:
                order = int(mode.rsplit('_', 1)[1])
            except (ValueError, IndexError):
                order = 1
            if self.high_order_models.get(order) is None:
                if not self._start_high_order_diagnostic(order, mode):
                    self._restore_surface_display_selection()
                return
        self.display_surface_mode = mode
        self.display_detrended = mode != 'raw'
        self._refresh_after_surface_change()

    def _refresh_after_surface_change(self):
        if self.cb_filter.currentIndex() == 3 and self.cb_sigma_residual.currentData() == 'follow_detrend':
            # The chosen face is an input to this existing filter mode. Reuse
            # the normal processing chain so a written slot and Recipe replay
            # describe the same effective data, without changing the filter.
            self._sigma_async_result = None
            self.update_analysis()
            return
        self._update_surface_display_metrics()
        # raw(mm) 与 residual(µm) 的纵轴单位和数量级不同，必须按新数据
        # 重新 autoscale；保留旧 ylim 会把绝大多数残差点裁出视野。
        self.update_plots_only(preserve_view=False)

    def _restore_surface_display_selection(self):
        mode = self.display_surface_mode
        if mode != 'raw' and self.high_order_models.get(int(mode.rsplit('_',1)[1])) is None:
            mode = 'raw'
        self.display_surface_mode = mode
        self.display_detrended = mode != 'raw'
        self.cb_surface_display.blockSignals(True)
        self.cb_surface_display.setCurrentIndex(max(0,self.cb_surface_display.findData(mode)))
        self.cb_surface_display.blockSignals(False)
        self._update_surface_display_metrics()

    def _start_high_order_diagnostic(self, order, requested_mode):
        inputs = self._high_order_inputs
        if inputs is None or self.last_metrics is None or self._task_thread is not None:
            self._show_status(f"{order}阶诊断暂不可用或已有后台任务。", 5000)
            return False
        revision = int(self._analysis_revision)
        self.lbl_surface_residual_metrics.setText(f"正在后台计算{order}阶残差…")

        def work(progress, cancel_event):
            if cancel_event.is_set():
                from .workers import TaskCancelled
                raise TaskCancelled()
            progress(10, f"正在计算{order}阶诊断模型")
            model = fit_polynomial_surface(*inputs, order)
            progress(100, f"{order}阶诊断模型计算完成")
            return revision, order, requested_mode, model

        def accept(result):
            result_revision, result_order, mode, model = result
            if result_revision != self._analysis_revision:
                return
            self.high_order_models[result_order] = model
            if str(self.cb_surface_display.currentData() or 'raw') == mode:
                self.display_surface_mode = mode
                self.display_detrended = True
                self._refresh_after_surface_change()

        def restore_selection():
            if revision != self._analysis_revision:
                return
            if str(self.cb_surface_display.currentData() or 'raw') == requested_mode:
                self._restore_surface_display_selection()

        def failed(message):
            if revision != self._analysis_revision:return
            restore_selection()
            self._show_status(f"{order}阶诊断计算失败: {message}", 8000)

        return self._run_background_task(
            f"{order}阶诊断", work, accept, on_error=failed,
            on_cancel=restore_selection)

    def _ensure_all_high_order_models(self):
        """Materialize export diagnostics on demand for output compatibility."""
        if self._high_order_inputs is None:
            return
        for order in (1, 2, 3):
            if order not in self.high_order_models:
                try:
                    self.high_order_models[order] = fit_polynomial_surface(
                        *self._high_order_inputs, order)
                except ValueError:
                    continue

    def _update_surface_display_metrics(self):
        self._refresh_single_display_metrics()
        self.lbl_surface_residual_metrics.hide()
        mode = getattr(self, 'display_surface_mode', 'raw')
        if mode == 'raw':
            return
        order = int(mode.rsplit('_', 1)[1])
        model = self.high_order_models.get(order)
        if model is None:
            self.lbl_surface_residual_metrics.setText(f'⚠ {order}阶显示面型不可用')
            self.lbl_surface_residual_metrics.setToolTip('当前有效点无法拟合所选阶数；请调整 ROI 或选择可用的显示面型。')
            self.lbl_surface_residual_metrics.show()
        elif float(model.get('condition', 0.0)) > 1e8:
            # Retain quality warnings; only the duplicate PV/RMS numbers were
            # removed. Hiding this warning would silently discard diagnostics.
            self.lbl_surface_residual_metrics.setText(f'⚠ {order}阶拟合病态')
            self.lbl_surface_residual_metrics.setToolTip('高阶设计矩阵条件数过大，结果对采样分布与噪声敏感，不宜作为判定依据。')
            self.lbl_surface_residual_metrics.show()

    def _get_plot_z(self, tx, ty, tz):
        """返回绘图/框选使用的Z值和轴标签。
        原始模式：Z使用内部单位mm；
        去倾斜模式：Z为相对当前最佳拟合平面的残差，单位µm。
        该函数返回显示/框选坐标；顶部指标由 display_metrics 按同一面型计算，原始测量数据不变。"""
        mode = getattr(self, 'display_surface_mode', 'raw')
        if mode != 'raw':
            try:
                order = int(mode.rsplit('_', 1)[1])
            except (ValueError, IndexError):
                order = 1
            model = self.high_order_models.get(order)
            if model is not None:
                fitted = evaluate_polynomial_surface(model, tx, ty)
                plot_z = (tz - fitted) * 1000.0
                return plot_z, f"{order}阶去除后残差 (µm)", f"{order}阶残差"
        if self.cb_filter.currentIndex() == 4:
            return tz, "高斯低通后 Z (mm)", "高斯后Z"
        return tz, "Z (mm)", "Z"

    @staticmethod
    def _analysis_data_fingerprint(idx, tx, ty, tz):
        """Collision-resistant point-set & value fingerprint (distinguishes any index subset or Z change)."""
        idx_arr = np.ascontiguousarray(idx, dtype=np.int64)
        h = hashlib.blake2b(digest_size=16)
        h.update(idx_arr.tobytes())
        h.update(np.ascontiguousarray(tz[idx_arr], dtype=np.float64).tobytes())
        # Include coordinate summary so XY transforms/edits cannot collide even if Z is unchanged.
        if len(idx_arr):
            step = max(1, len(idx_arr) // 4096)
            h.update(np.ascontiguousarray(tx[idx_arr[::step]], dtype=np.float64).tobytes())
            h.update(np.ascontiguousarray(ty[idx_arr[::step]], dtype=np.float64).tobytes())
        return (int(len(idx_arr)), h.digest())

    def _build_sigma_cache_key(self, idx, tx, ty, tz, sigma_k, sigma_iter, sigma_order, detrend_order):
        return (
            'sigma-v2',
            int(self._df_version),
            self._analysis_data_fingerprint(idx, tx, ty, tz),
            tuple(self.transform_pipeline),
            repr(self.roi_shapes) if self.roi_enabled else '',
            float(sigma_k),
            int(sigma_iter),
            str(sigma_order),
            int(detrend_order),
        )

    def _build_local_median_cache_key(self, idx, tx, ty, tz, neighbor_k, threshold_mm):
        return (
            'local-median-v1',
            int(self._df_version),
            self._analysis_data_fingerprint(idx, tx, ty, tz),
            tuple(self.transform_pipeline),
            repr(self.roi_shapes) if self.roi_enabled else '',
            int(neighbor_k),
            float(threshold_mm),
        )

    def _build_spatial_cache_key(self, active_idx, tx, ty, tz, gaussian_sigma):
        return (
            'spatial-v2',
            int(self._df_version),
            self._analysis_data_fingerprint(active_idx, tx, ty, tz),
            tuple(self.transform_pipeline),
            repr(self.roi_shapes) if self.roi_enabled else '',
            float(gaussian_sigma),
        )

    def _schedule_analysis_background_task(self, name, work, accept, *, on_error=None,
                                           timeout_s=None, wait_message=None):
        """Launch or coalesce a background analysis task without piling up queues."""
        if self._task_thread is not None:
            self._pending_sigma_reanalysis = True
            self._import_mapping_ready = True
            if self._task_kind in ('analysis', 'roi_rebuild'):
                # Supersede outdated analysis task instead of blocking or queuing duplicates.
                self._cancel_background_task()
            self._show_status(wait_message or f"数据已更新，正在等待后台执行{name}。")
            return False
        return self._run_background_task(
            name, work, accept,
            on_error=on_error or (lambda message: self._show_status(f"{name}失败：{message}", 12000)),
            timeout_s=timeout_s,
            task_kind='analysis')

    def set_xy_filtered_display_mode(self, mode):
        mode = mode if mode in ('dimmed', 'hide', 'raw') else 'dimmed'
        if mode == getattr(self, 'xy_filtered_display_mode', 'dimmed'):
            self._sync_xy_filtered_toggle_button()
            return
        self.xy_filtered_display_mode = mode
        if hasattr(self, 'cb_color_scale'):
            self.cb_color_scale.set_filtered_display_mode(mode, emit=False)
        self._sync_xy_filtered_toggle_button()
        self.update_plots_only(preserve_view=True)

    def _cycle_xy_filtered_display_mode(self):
        order = ('dimmed', 'hide', 'raw')
        cur = getattr(self, 'xy_filtered_display_mode', 'dimmed')
        nxt = order[(order.index(cur) + 1) % len(order)] if cur in order else 'dimmed'
        self.set_xy_filtered_display_mode(nxt)

    def _sync_xy_filtered_toggle_button(self):
        btn = getattr(getattr(self, 'canvas', None), 'btn_xy_filtered_toggle', None)
        if btn is None:
            return
        n_filt = int(getattr(self, 'n_filtered', 0) or 0)
        if n_filt <= 0:
            btn.hide()
            return
        mode = getattr(self, 'xy_filtered_display_mode', 'dimmed')
        labels = {
            'dimmed': f'剔除点: 灰显 ({n_filt:,})',
            'hide': f'剔除点: 隐藏 ({n_filt:,})',
            'raw': f'剔除点: 原样 ({n_filt:,})',
        }
        btn.setText(labels.get(mode, labels['dimmed']))
        btn.show()

    def update_analysis(self):
        self._point_selection_ready = False
        if self.df_raw is None: return
        self._history_sync()
        if hasattr(self, 'adjustment_panel'):
            self._parallel_revision = int(getattr(self, '_parallel_revision', 0) or 0) + 1
            self.parallel_result = None
            self.adjustment_panel.invalidate('主控处理或 ROI 已更新；面槽保留设置时快照，请重新设置对应面并计算平行度。')
            self._update_parallel_result_ui()
        total_started = time.perf_counter()
        try:
            tx, ty, tz = self.get_final_transformed_data(self.df_raw)
            self._update_pipeline_label()
            matrix_rc = self._matrix_rc_for_current_data()
            roi_mask_all = None

            manual_deleted = int((~self.manual_mask).sum())
            idx = np.where(self.manual_mask)[0]
            self.last_roi_keep_count = None
            if len(idx) < 3 and not self._roi_is_active():
                self._analysis_revision += 1
                self.active_idx = idx
                self._point_selection_ready = bool(len(idx))
                self._analysis_z_full = np.asarray(tz, dtype=float).copy()
                self.n_filtered = 0
                self.last_metrics = None
                self.current_coeffs = None
                self.high_order_models = {}
                self._clear_result_labels()
                self._show_status("有效点少于 3 个，未拟合平面；可写入拓展模块作为点特征。", 10000)
                self.draw_plots(tx, ty, tz, roi_mask_all=roi_mask_all)
                self.setup_selectors()
                return

            if self._roi_is_active():
                mask_started = time.perf_counter()
                roi_hit, roi_key, cached_roi_mask = self._lookup_effective_roi_mask_cached(
                    tx, ty, tz, matrix_rc=matrix_rc)
                has_smart_roi = any(
                    r.get('enabled', True) and r.get('type') == 'smart_face'
                    for r in (self.roi_shapes or [])
                )
                async_roi_threshold = 100_000 if has_smart_roi else 250_000
                if not roi_hit and self.isVisible() and len(tx) > async_roi_threshold:
                    self.last_metrics = None
                    self._clear_result_labels()
                    snap_tx = np.asarray(tx, dtype=float).copy()
                    snap_ty = np.asarray(ty, dtype=float).copy()
                    snap_tz = np.asarray(tz, dtype=float).copy()
                    snap_matrix = (
                        (np.asarray(matrix_rc[0]).copy(), np.asarray(matrix_rc[1]).copy())
                        if matrix_rc is not None else None
                    )
                    snap_shapes = deepcopy(self.roi_shapes)
                    snap_manual = (np.asarray(self.manual_mask, dtype=bool).copy()
                                   if self.manual_mask is not None else None)
                    expected_roi_key = roi_key

                    def roi_work(progress, cancel_event):
                        keep_mask = self._roi_keep_mask_for_arrays(
                            snap_tx, snap_ty, snap_tz, snap_shapes, True,
                            matrix_rc=snap_matrix, topology_domain_mask=snap_manual,
                            cancel_event=cancel_event, progress=progress, background=True)
                        return expected_roi_key, keep_mask

                    def roi_accept(payload):
                        done_key, keep_mask = payload
                        if self.df_raw is None:
                            return
                        cur_tx, cur_ty, cur_tz = self.get_final_transformed_data(self.df_raw)
                        cur_matrix = self._matrix_rc_for_current_data()
                        _, cur_key, _ = self._lookup_effective_roi_mask_cached(
                            cur_tx, cur_ty, cur_tz, matrix_rc=cur_matrix)
                        if cur_key != done_key:
                            # Input changed while rebuilding ROI: discard stale result and recompute latest.
                            self._pending_sigma_reanalysis = True
                            return
                        self._store_effective_roi_mask_cached(done_key, keep_mask)
                        self.update_analysis()

                    self._schedule_analysis_background_task(
                        "重建 ROI 掩码", roi_work, roi_accept,
                        wait_message="数据或 ROI 已变化，正在等待后台重建 ROI 掩码。")
                    return

                roi_mask_all = (cached_roi_mask if roi_hit else
                                self._get_effective_roi_mask_cached(tx, ty, tz, matrix_rc=matrix_rc))
                mask_seconds = time.perf_counter() - mask_started
                idx = idx[roi_mask_all[idx]]
                self.last_roi_keep_count = int(len(idx))
                if len(idx) < 3:
                    self._analysis_revision += 1
                    self.active_idx = idx
                    self._point_selection_ready = bool(len(idx))
                    self._analysis_z_full = np.asarray(tz, dtype=float).copy()
                    self.n_filtered = 0
                    self.last_metrics = None
                    self.current_coeffs = None
                    self.high_order_models = {}
                    self._clear_result_labels()
                    self.lbl_filter_info.setText(
                        f"滤波剔除: 0 点 | 手动删除: {manual_deleted} 点 | ROI保留: {len(idx)} 点 | 参与拟合: {len(idx)} 点")
                    self._refresh_roi_ui(update=False, effective_roi_mask=roi_mask_all)
                    self._show_status("ROI 内有效点少于 3 个，未拟合平面；可写入拓展模块作为点特征。", 10000)
                    self.draw_plots(tx, ty, tz, roi_mask_all=roi_mask_all)
                    self.setup_selectors()
                    return

            else:
                mask_seconds = 0.0
            analysis_started = time.perf_counter()
            xb, yb, zb = tx[idx], ty[idx], tz[idx]

            # 1. 滤波（主界面与批量共用同一分发 filter_keep_mask）
            self._import_ui_stage(95, '正在按当前参数执行异常点滤波')
            mode = self.cb_filter.currentIndex()
            self.n_filtered = 0
            sigma_order = str(self.cb_sigma_residual.currentData() or 'order1')
            sigma_k_value = float(self.spin_sigma.value())
            sigma_iter_value = int(self.spin_sigma_iter.value())
            neighbor_k_value = int(self.spin_k.value())
            threshold_value = float(self.spin_thresh.value()) * 1e-3
            detrend_order_value = self._current_detrend_order()

            # Mode 2: 局部中位数滤波（大数据走后台分块计算，不阻塞 UI）
            local_median_key = (
                self._build_local_median_cache_key(
                    idx, tx, ty, tz, neighbor_k_value, threshold_value)
                if mode == 2 else None
            )
            local_median_cached = getattr(self, '_local_median_async_result', None)
            if mode == 2 and self.isVisible() and len(idx) > 100_000 and (
                    local_median_cached is None or local_median_cached[0] != local_median_key):
                self.last_metrics = None
                self._clear_result_labels()
                snap_xb, snap_yb, snap_zb = xb.copy(), yb.copy(), zb.copy()
                expected_lm_key = local_median_key

                def local_median_work(progress, cancel_event):
                    result = self.filter_keep_mask(
                        snap_xb, snap_yb, snap_zb, 2,
                        k=neighbor_k_value,
                        threshold_mm=threshold_value,
                        cancel_event=cancel_event,
                        progress=progress,
                        return_summary=True)
                    return expected_lm_key, result

                def local_median_accept(payload):
                    key, result = payload
                    if self.df_raw is None or self.cb_filter.currentIndex() != 2:
                        return
                    cur_tx, cur_ty, cur_tz = self.get_final_transformed_data(self.df_raw)
                    cur_idx = np.where(self.manual_mask)[0]
                    if self._roi_is_active():
                        cur_hit, _, cur_roi = self._lookup_effective_roi_mask_cached(
                            cur_tx, cur_ty, cur_tz, matrix_rc=self._matrix_rc_for_current_data())
                        if not cur_hit:
                            self._pending_sigma_reanalysis = True
                            return
                        cur_idx = cur_idx[cur_roi[cur_idx]]
                    cur_key = self._build_local_median_cache_key(
                        cur_idx, cur_tx, cur_ty, cur_tz,
                        int(self.spin_k.value()), float(self.spin_thresh.value()) * 1e-3)
                    if cur_key != key:
                        self._pending_sigma_reanalysis = True
                        return
                    self._local_median_async_result = (key, result)
                    self.update_analysis()

                self._schedule_analysis_background_task(
                    "局部中位数滤波", local_median_work, local_median_accept,
                    wait_message="数据已载入，正在等待后台执行局部中位数滤波。")
                return

            # Mode 3: 迭代σ裁剪（使用可靠指纹缓存键 + 接受时二次核对版本）
            sigma_key = (
                self._build_sigma_cache_key(
                    idx, tx, ty, tz,
                    sigma_k_value, sigma_iter_value, sigma_order, detrend_order_value)
                if mode == 3 else None
            )
            async_result = self._sigma_async_result
            if mode == 3 and self.isVisible() and len(idx) > 250_000 and (
                    async_result is None or async_result[0] != sigma_key):
                self.last_metrics = None
                self._clear_result_labels()
                snap_xb, snap_yb, snap_zb = xb.copy(), yb.copy(), zb.copy()
                expected_sigma_key = sigma_key

                def sigma_work(progress, cancel_event):
                    progress(5, f"正在后台拟合σ残差模型（{len(snap_zb):,} 点）")
                    result = self.filter_keep_mask(
                        snap_xb, snap_yb, snap_zb, mode, k=neighbor_k_value,
                        threshold_mm=threshold_value,
                        sigma_k=sigma_k_value,
                        sigma_iters=sigma_iter_value,
                        sigma_residual_order=sigma_order,
                        detrend_order=detrend_order_value,
                        cancel_event=cancel_event, return_summary=True)
                    progress(100, "高阶σ残差筛选完成")
                    return expected_sigma_key, result

                def sigma_accept(payload):
                    key, result = payload
                    if self.df_raw is None or self.cb_filter.currentIndex() != 3:
                        return
                    cur_tx, cur_ty, cur_tz = self.get_final_transformed_data(self.df_raw)
                    cur_idx = np.where(self.manual_mask)[0]
                    if self._roi_is_active():
                        cur_hit, _, cur_roi = self._lookup_effective_roi_mask_cached(
                            cur_tx, cur_ty, cur_tz, matrix_rc=self._matrix_rc_for_current_data())
                        if not cur_hit:
                            self._pending_sigma_reanalysis = True
                            return
                        cur_idx = cur_idx[cur_roi[cur_idx]]
                    cur_key = self._build_sigma_cache_key(
                        cur_idx, cur_tx, cur_ty, cur_tz,
                        float(self.spin_sigma.value()),
                        int(self.spin_sigma_iter.value()),
                        str(self.cb_sigma_residual.currentData() or 'order1'),
                        self._current_detrend_order())
                    if cur_key != key:
                        # Discard stale sigma result that no longer matches current data/mask/params.
                        self._pending_sigma_reanalysis = True
                        return
                    self._sigma_async_result = (key, result)
                    self.update_analysis()

                self._schedule_analysis_background_task(
                    "迭代σ裁剪", sigma_work, sigma_accept,
                    wait_message="数据已载入，正在等待后台执行高阶σ残差筛选。")
                return

            if mode == 2 and local_median_cached is not None and local_median_cached[0] == local_median_key:
                keep, sigma_summary = local_median_cached[1]
            elif mode == 3 and async_result is not None and async_result[0] == sigma_key:
                keep, sigma_summary = async_result[1]
            else:
                keep, sigma_summary = self.filter_keep_mask(
                    xb, yb, zb, mode,
                    k=neighbor_k_value,
                    threshold_mm=threshold_value,
                    sigma_k=sigma_k_value,
                    sigma_iters=sigma_iter_value,
                    sigma_residual_order=sigma_order,
                    detrend_order=detrend_order_value, return_summary=True)
                if mode == 2 and local_median_key is not None:
                    self._local_median_async_result = (local_median_key, (keep, sigma_summary))
                elif mode == 3 and sigma_key is not None:
                    self._sigma_async_result = (sigma_key, (keep, sigma_summary))
            self.last_sigma_summary = sigma_summary
            if sigma_summary is None:
                self.import_info.pop('sigma_clip', None)
            else:
                self.import_info['sigma_clip'] = dict(sigma_summary)
            if mode != 0 and keep.sum() < 3:
                self._show_status("滤波后点数不足 3 个，已自动退回未滤波状态。请调整参数。", 10000)
                self.active_idx = idx
            else:
                self.active_idx = idx[keep]
                self.n_filtered = int(len(idx) - keep.sum())

            fx, fy = tx[self.active_idx], ty[self.active_idx]
            fz = tz[self.active_idx]
            self.last_spatial_filter_summary = None
            self.import_info.pop('spatial_gaussian', None)
            analysis_tz = tz
            if mode == 4:
                gaussian_sigma_value = float(self.spin_gaussian_sigma.value())
                active_matrix_rc = None
                if matrix_rc is not None:
                    active_matrix_rc = (
                        np.asarray(matrix_rc[0])[self.active_idx],
                        np.asarray(matrix_rc[1])[self.active_idx])
                spatial_key = self._build_spatial_cache_key(
                    self.active_idx, tx, ty, tz, gaussian_sigma_value)
                cached_spatial = self._spatial_async_result
                if (self.isVisible() and len(self.active_idx) > 250_000 and
                        (cached_spatial is None or cached_spatial[0] != spatial_key)):
                    self.last_metrics = None
                    self._clear_result_labels()
                    snap_fx, snap_fy, snap_fz = fx.copy(), fy.copy(), fz.copy()
                    snap_active_matrix = (
                        (active_matrix_rc[0].copy(), active_matrix_rc[1].copy())
                        if active_matrix_rc is not None else None
                    )
                    expected_spatial_key = spatial_key

                    def gaussian_work(progress, cancel_event):
                        progress(5, f"正在后台构建空间高斯邻域（{len(snap_fz):,} 点）")
                        result = self.spatial_gaussian_filter(
                            snap_fx, snap_fy, snap_fz,
                            sigma_mm=gaussian_sigma_value,
                            matrix_rc=snap_active_matrix,
                            cancel_event=cancel_event, return_summary=True)
                        progress(100, "空间高斯低通完成")
                        return expected_spatial_key, result

                    def gaussian_accept(payload):
                        key, result = payload
                        if self.df_raw is None or self.cb_filter.currentIndex() != 4:
                            return
                        cur_tx, cur_ty, cur_tz = self.get_final_transformed_data(self.df_raw)
                        cur_idx = np.where(self.manual_mask)[0]
                        if self._roi_is_active():
                            cur_hit, _, cur_roi = self._lookup_effective_roi_mask_cached(
                                cur_tx, cur_ty, cur_tz, matrix_rc=self._matrix_rc_for_current_data())
                            if not cur_hit:
                                self._pending_sigma_reanalysis = True
                                return
                            cur_idx = cur_idx[cur_roi[cur_idx]]
                        cur_key = self._build_spatial_cache_key(
                            cur_idx, cur_tx, cur_ty, cur_tz, float(self.spin_gaussian_sigma.value()))
                        if cur_key != key:
                            self._pending_sigma_reanalysis = True
                            return
                        self._spatial_async_result = (key, result)
                        self.update_analysis()

                    self._schedule_analysis_background_task(
                        "空间高斯低通", gaussian_work, gaussian_accept,
                        wait_message="数据已载入，正在等待后台执行空间高斯低通。")
                    return
                if cached_spatial is not None and cached_spatial[0] == spatial_key:
                    fz, spatial_summary = cached_spatial[1]
                else:
                    fz, spatial_summary = self.spatial_gaussian_filter(
                        fx, fy, fz,
                        sigma_mm=gaussian_sigma_value,
                        matrix_rc=active_matrix_rc, return_summary=True)
                    self._spatial_async_result = (spatial_key, (fz, spatial_summary))
                analysis_tz = tz.copy()
                analysis_tz[self.active_idx] = fz
                self.last_spatial_filter_summary = spatial_summary
                self.import_info['spatial_gaussian'] = dict(spatial_summary)
            self._analysis_z_full = analysis_tz

            info_parts = [f"滤波剔除: {self.n_filtered} 点", f"手动删除: {manual_deleted} 点"]
            if self._roi_is_active():
                info_parts.append(f"ROI保留: {self.last_roi_keep_count} 点")
            info_parts.append(f"参与拟合: {len(self.active_idx)} 点")
            if sigma_summary is not None:
                info_parts.append(
                    f"σ残差: {sigma_summary['actual_order']}阶 | 实际迭代: "
                    f"{sigma_summary['actual_iterations']}")
            if self.last_spatial_filter_summary is not None:
                info_parts.append(
                    f"高斯σ={self.last_spatial_filter_summary['sigma_mm']:.4g} mm | "
                    f"Z变化RMS={self.last_spatial_filter_summary['rms_change_um']:.3f} µm")
            self.lbl_filter_info.setText(" | ".join(info_parts))
            if sigma_summary and sigma_summary.get('fallback_reason'):
                self._show_status(
                    f"σ残差模型已从请求的{sigma_summary['requested_order']}阶降为"
                    f"{sigma_summary['actual_order']}阶：{sigma_summary['fallback_reason']}", 15000)

            self.import_info['final_effective_rows'] = int(len(self.active_idx))
            self.import_info['analysis_rows'] = int(len(self.df_raw))

            # 2. 最终拟合与指标（与批量处理共用 compute_plane_metrics）
            self._import_ui_stage(96, '正在计算平面、PV、Rx/Ry 和高阶残差')
            try:
                m = self.compute_plane_metrics(fx, fy, fz)
            except ValueError as exc:
                # The XYZ selection is still usable when Z(X,Y) has no fit.
                self.last_metrics = None
                self.current_coeffs = None
                self.high_order_models = {}
                self._high_order_inputs = None
                self._analysis_revision += 1
                self._clear_result_labels()
                self.lbl_eqn.setText("高度面拟合不可用")
                self.lbl_eqn.setToolTip(str(exc))
                for label in (self.lbl_z, self.lbl_pv, self.lbl_ttv, self.lbl_rx, self.lbl_ry, self.lbl_std3):
                    label.setText("不可用")
                    label.setToolTip(str(exc))
                self._update_surface_display_metrics()
                self.draw_plots(tx, ty, analysis_tz, roi_mask_all=roi_mask_all)
                self.setup_selectors()
                self._refresh_roi_ui(update=False, effective_roi_mask=roi_mask_all)
                self._point_selection_ready = True
                self._show_status(f"高度面拟合不可用：{exc}", 10000)
                return
            c = m['coeffs']
            self.current_coeffs = c
            mean_z, ttv, pv, rx, ry = m['mean_z'], m['ttv'], m['pv'], m['rx'], m['ry']

            self._analysis_revision += 1
            self._high_order_inputs = (fx, fy, fz)
            self.high_order_models = {}
            requested_order = 1
            if self.display_surface_mode != 'raw':
                try:
                    requested_order = int(self.display_surface_mode.rsplit('_', 1)[1])
                except (ValueError, IndexError):
                    requested_order = 1
            for order in sorted({1, requested_order}):
                try:
                    self.high_order_models[order] = fit_polynomial_surface(fx, fy, fz, order)
                except ValueError:
                    # Small or degenerate ROIs can make higher orders unavailable while
                    # the authoritative plane result remains valid.
                    continue

            self.last_metrics = {'a': m['a'], 'b': m['b'], 'c': m['c'],
                                  'mean_z': mean_z, 'rms': m['rms'], 'std3': m['std3'],
                                  'pv': pv, 'ttv': ttv,
                                  'rx': rx, 'ry': ry,
                                  'estimated': self._current_metric_quality()['estimated'],
                                  'quality_label': self._current_metric_quality()['label']}
            self.last_metrics['high_order'] = {
                order: {
                    'residual_pv_um': model['residual_pv_um'],
                    'residual_rms_um': model['residual_rms_um'],
                    'fit_pv_um': model['fit_pv_um'],
                    'r_squared': model['r_squared'],
                    'condition': model['condition'],
                }
                for order, model in self.high_order_models.items()
            }

            # UI 更新
            quality = self._current_metric_quality()
            approx = "≈" if quality['estimated'] else ""
            relation = "≈" if quality['estimated'] else "="
            self.lbl_eqn.setText(f"Z {relation} {c[0]:.4f}·X + {c[1]:.4f}·Y + {c[2]:.4f}")
            # 单位已在结果卡片标题中展示，这里只写数值，避免重复
            self.lbl_z.setText(f"{approx}{mean_z:.5f}")
            self.lbl_pv.setText(f"{approx}{pv:.3f}"); self.lbl_ttv.setText(f"{approx}{ttv:.3f}")
            self.lbl_rx.setText(f"{approx}{rx:.2f}"); self.lbl_ry.setText(f"{approx}{ry:.2f}")
            self._refresh_judgment('single')
            self._update_surface_display_metrics()
            if quality['estimated']:
                self._show_status(f"{quality['label']}：{quality['warning']}", 12000)
            analysis_seconds = time.perf_counter() - analysis_started
            plot_started = time.perf_counter()
            self._import_ui_stage(99, '正在准备四视图与显示数据')
            self.draw_plots(tx, ty, analysis_tz, roi_mask_all=roi_mask_all)
            plot_seconds = time.perf_counter() - plot_started
            self.setup_selectors()
            self._refresh_roi_ui(update=False, effective_roi_mask=roi_mask_all)
            self._point_selection_ready = True
            self.smart_roi_performance.update({
                'mask_combine_seconds': float(mask_seconds),
                'analysis_seconds': float(analysis_seconds),
                'plot_seconds': float(plot_seconds),
                'total_seconds': float(time.perf_counter() - total_started),
            })
            if hasattr(self, 'lbl_roi_info'):
                perf = self.smart_roi_performance
                self.lbl_roi_info.setToolTip(
                    f"拓扑 {perf.get('topology_seconds', 0.0):.3f}s "
                    f"({perf.get('topology_cache', '--')}) | 抓面 {perf.get('grow_seconds', 0.0):.3f}s | "
                    f"Mask {perf.get('mask_combine_seconds', 0.0):.4f}s | "
                    f"分析 {perf.get('analysis_seconds', 0.0):.3f}s | "
                    f"绘图 {perf.get('plot_seconds', 0.0):.3f}s | 总计 {perf.get('total_seconds', 0.0):.3f}s\n"
                    f"Topology input {perf.get('topology_input_count', perf.get('points', 0)):,} | "
                    f"Candidate {perf.get('candidate_after_residual', perf.get('candidate_input_count', 0)):,} | "
                    f"Connected {perf.get('connected_result_count', perf.get('selected', 0)):,}\n"
                    f"Fast {perf.get('fast_accept', 0):,} | Reject {perf.get('fast_reject', 0):,} | "
                    f"Slow {perf.get('slow_path', 0):,} | 局部拟合 {perf.get('local_plane_fits', 0):,}")
        except Exception as e:
            self.last_metrics = None
            self.current_coeffs = None
            self.high_order_models = {}
            self._clear_result_labels()
            self._update_surface_display_metrics()
            self._show_status(f"分析无效: {e}", 10000)
        finally:
            # Smart ROI analysis can fill diagnostic/spacing metadata. Keep it
            # in the current snapshot without treating it as another user edit.
            self._history_sync(record=False)

    def _draw_temp_selection_overlay(self, tx, ty, plot_z_all, display_limit):
        """Draw one display-only sample of the current selection in all views."""
        for artist in getattr(self, '_temp_selection_overlay_artists', {}).values():
            if artist.axes is not None:
                try:
                    artist.remove()
                except ValueError:
                    pass  # A full redraw may already have cleared this artist.
        self._temp_selection_overlay_artists = {}
        self._last_temp_selection_display_indices = np.array([], dtype=int)
        mask = self.temp_selected_mask
        if mask is None or len(mask) != len(tx) or not np.any(mask):
            return

        selected_idx = np.flatnonzero(mask)
        overlay_limit = max(1, min(int(display_limit), 25_000))
        if len(selected_idx) > overlay_limit:
            selected_idx = spatial_lod_indices(tx,ty,selected_idx,overlay_limit)
        self._last_temp_selection_display_indices = selected_idx.copy()

        txs = tx[selected_idx]
        tys = ty[selected_idx]
        tzs = plot_z_all[selected_idx]
        params = {
            'c': 'red', 's': 50, 'marker': 'x', 'linewidths': 2,
            'zorder': 10, 'label': '_temp_selection_overlay',
        }
        self._temp_selection_overlay_artists['XY'] = self.canvas.ax_xy.scatter(
            txs, tys, **params)
        self._temp_selection_overlay_artists['XZ'] = self.canvas.ax_xz.scatter(
            txs, tzs, **params)
        self._temp_selection_overlay_artists['YZ'] = self.canvas.ax_yz.scatter(
            tys, tzs, **params)
        # Axes3D recomputes collection zorders during every draw, overriding
        # scatter's explicit zorder. A marker-only Line3D keeps this selection
        # aid above the cloud/fit plane while still projecting the true XYZ
        # coordinates on rotation (no artificial height offset).
        self._temp_selection_overlay_artists['3D'], = self.canvas.ax3d.plot(
            txs, tys, tzs, linestyle='None', marker='x', color='red',
            markersize=np.sqrt(50), markeredgewidth=2, zorder=10,
            label='_temp_selection_overlay')
        self._temp_selection_overlay_artists['3D'].set_clip_box(self.canvas.ax3d.figure.bbox)

    def update_selection_overlay_only(self):
        """Selection is a foreground aid: never invalidate the XY source/cache."""
        data = getattr(self, '_selection_plot_data', None)
        if self.df_raw is None or self.active_idx is None or data is None:
            return
        axes = [self.canvas.ax_xy, self.canvas.ax_xz, self.canvas.ax_yz, self.canvas.ax3d]
        limits = [(ax.get_xlim(), ax.get_ylim()) for ax in axes]
        zlim = self.canvas.ax3d.get_zlim3d()
        self._draw_temp_selection_overlay(*data, self._display_limit())
        for ax, (xlim, ylim) in zip(axes, limits):
            ax.set_xlim(xlim, emit=False)
            ax.set_ylim(ylim, emit=False)
        self.canvas.ax3d.set_zlim3d(zlim, emit=False)
        for ax in axes:
            ax.figure.canvas.draw_idle()

    def _remember_plot_home_state(self):
        """Remember the unzoomed limits and 3D camera for per-view reset."""
        self._plot_home_limits = {
            'XY': (self.canvas.ax_xy.get_xlim(), self.canvas.ax_xy.get_ylim()),
            'XZ': (self.canvas.ax_xz.get_xlim(), self.canvas.ax_xz.get_ylim()),
            'YZ': (self.canvas.ax_yz.get_xlim(), self.canvas.ax_yz.get_ylim()),
            '3D': (
                self.canvas.ax3d.get_xlim3d(), self.canvas.ax3d.get_ylim3d(),
                self.canvas.ax3d.get_zlim3d(), self.canvas.ax3d.elev,
                self.canvas.ax3d.azim, getattr(self.canvas.ax3d, 'roll', 0.0),
            ),
        }

    def _set_parameters_collapsed(self, collapsed):
        """Free plot space without rebuilding controls or changing parameters."""
        if collapsed:
            self._parameter_panel_sizes = self.main_splitter.sizes()
            self.tabs.hide()
            self.rail_header.addWidget(self.btn_toggle_parameters)
            self.sidebar_shell.hide()
        else:
            self.sidebar_header.addWidget(self.btn_toggle_parameters)
            self.sidebar_shell.show()
            self.tabs.show()
            self._apply_parameter_width()
        label = "展开左侧参数区" if collapsed else "收起左侧参数区"
        bind_icon(self.btn_toggle_parameters, lambda: workspace_icon("sidebar"))
        self.btn_toggle_parameters.setToolTip(label)
        self.btn_toggle_parameters.setAccessibleName(label)

    @staticmethod
    def _default_parameter_width(window_width):
        return int(round(np.interp(window_width,[1366,1600,1920,2560],[320,360,400,420])))

    def _apply_parameter_width(self):
        if not hasattr(self,'main_splitter') or self.sidebar_shell.isHidden():
            return
        width = self._preferred_parameter_width or self._default_parameter_width(self.width())
        self.main_splitter.setSizes([width,max(1,self.main_splitter.width()-width)])

    def _remember_parameter_width(self, position, index):
        if self.sidebar_shell.isHidden():
            return
        width = self.main_splitter.sizes()[0]
        if width >= 280:
            self._preferred_parameter_width = max(280,min(480,width))
            self.settings.setValue('ui/parameter_width',self._preferred_parameter_width)

    def resizeEvent(self,event):
        super().resizeEvent(event)
        if hasattr(self,'main_splitter'):
            QTimer.singleShot(0,self._apply_parameter_width)

    def showEvent(self,event):
        super().showEvent(event)
        self._apply_parameter_width()

    def _clear_projection_hover(self, draw=False):
        changed_canvases = set()
        for entry in getattr(self, '_projection_hover', {}).values():
            annotation = entry.get('annotation')
            if annotation is not None and annotation.get_visible():
                annotation.set_visible(False)
                changed_canvases.add(entry['axis'].figure.canvas)
        if draw:
            for canvas in changed_canvases:
                canvas.draw_idle()

    def _configure_projection_hover(self, tx, ty, raw_z, display_z,
                                    xy_indices, detail_indices, z_label, side_indices=None):
        """Bind visible projection points to their source rows for hover."""
        self._projection_hover = {}
        self._projection_hover_trees = {}
        side_indices = side_indices or {}
        definitions = {
            'XY': (self.canvas.ax_xy, np.asarray(xy_indices, dtype=int), tx, ty),
            'XZ': (self.canvas.ax_xz, np.asarray(side_indices.get('XZ', detail_indices), dtype=int), tx, display_z),
            'YZ': (self.canvas.ax_yz, np.asarray(side_indices.get('YZ', detail_indices), dtype=int), ty, display_z),
        }
        for view, (axis, indices, horizontal, vertical) in definitions.items():
            if len(indices):
                finite = (np.isfinite(horizontal[indices]) &
                          np.isfinite(vertical[indices]) &
                          np.isfinite(tx[indices]) & np.isfinite(ty[indices]) &
                          np.isfinite(display_z[indices]) & np.isfinite(raw_z[indices]))
                indices = indices[finite]
            annotation = axis.annotate(
                '', xy=(0.0, 0.0), xytext=(12, 12), textcoords='offset points',
                ha='left', va='bottom', fontsize=9, color='#1f2933', zorder=30,
                bbox=dict(boxstyle='round,pad=0.42', fc='white', ec='#2f6db0',
                          lw=0.9, alpha=0.96),
                arrowprops=dict(arrowstyle='-', color='#2f6db0', lw=0.8))
            # Transient query text must never affect constrained_layout's axes box.
            # Otherwise the tooltip changes the projection, which moves its own
            # target and causes an apparent zoom oscillation on subsequent draws.
            annotation.set_in_layout(False)
            annotation.set_visible(False)
            self._projection_hover[view] = {
                'axis': axis, 'indices': indices,
                'horizontal': np.asarray(horizontal),
                'vertical': np.asarray(vertical),
                'tx': np.asarray(tx), 'ty': np.asarray(ty),
                'raw_z': np.asarray(raw_z), 'display_z': np.asarray(display_z),
                'z_label': str(z_label), 'annotation': annotation,
            }

    @staticmethod
    def _hover_transform_signature(axis):
        return (tuple(map(float, axis.get_xlim())), tuple(map(float, axis.get_ylim())),
                float(axis.figure.dpi), tuple(map(float, axis.bbox.bounds)))

    def on_projection_hover(self, event):
        """Show source XYZ for the nearest actually rendered projection point."""
        now = time.perf_counter()
        if now - getattr(self, '_projection_hover_last_motion', 0.0) < 0.03:
            return
        self._projection_hover_last_motion = now
        axis_to_view = {
            self.canvas.ax_xy: 'XY', self.canvas.ax_xz: 'XZ',
            self.canvas.ax_yz: 'YZ',
        }
        view = axis_to_view.get(getattr(event, 'inaxes', None))
        event_key = str(getattr(event, 'key', '') or '').casefold()
        ctrl_pressed = (self.btn_point_query.isChecked() or 'control' in event_key or 'ctrl' in event_key or
                        bool(QApplication.keyboardModifiers() &
                             Qt.KeyboardModifier.ControlModifier))
        if (not ctrl_pressed or view is None
                or str(getattr(self, 'selection_mode', 'delete')).startswith('roi_')
                or getattr(self, '_task_thread', None) is not None
                or event.x is None or event.y is None):
            self._clear_projection_hover(draw=True)
            return
        entry = getattr(self, '_projection_hover', {}).get(view)
        if entry is None or len(entry['indices']) == 0:
            self._clear_projection_hover(draw=True)
            return
        axis = entry['axis']
        signature = self._hover_transform_signature(axis)
        cached = self._projection_hover_trees.get(view)
        if cached is None or cached[0] != signature:
            idx = entry['indices']
            screen_xy = axis.transData.transform(np.column_stack([
                entry['horizontal'][idx], entry['vertical'][idx]]))
            tree = cKDTree(screen_xy)
            cached = (signature, tree)
            self._projection_hover_trees[view] = cached
        distance, local_index = cached[1].query(
            [float(event.x), float(event.y)], distance_upper_bound=8.0)
        if not np.isfinite(distance) or int(local_index) >= len(entry['indices']):
            self._clear_projection_hover(draw=True)
            return
        source_index = int(entry['indices'][int(local_index)])
        current_z = float(entry['display_z'][source_index])
        raw_z = float(entry['raw_z'][source_index])
        if view == 'XY':
            anchor = (float(entry['tx'][source_index]), float(entry['ty'][source_index]))
        elif view == 'XZ':
            anchor = (float(entry['tx'][source_index]), current_z)
        else:
            anchor = (float(entry['ty'][source_index]), current_z)
        lines = [
            f"X: {entry['tx'][source_index]:.6g} mm",
            f"Y: {entry['ty'][source_index]:.6g} mm",
        ]
        if entry['z_label'] == 'Z (mm)' and np.isclose(current_z, raw_z, rtol=0.0, atol=1e-15):
            lines.append(f"Z: {current_z:.9g} mm")
        else:
            current_unit = 'µm' if 'µm' in entry['z_label'] else 'mm'
            lines.append(f"当前显示 Z: {current_z:.9g} {current_unit}")
            lines.append(f"原始 Z: {raw_z:.9g} mm")
        annotation = entry['annotation']
        text = '\n'.join(lines)
        if annotation.get_visible() and annotation.xy == anchor and annotation.get_text() == text:
            return
        self._clear_projection_hover(draw=True)
        annotation.xy = anchor
        # Keep the query inside the canvas at the top and right edges.
        near_right = event.x > axis.bbox.x0 + axis.bbox.width * 0.65
        near_top = event.y > axis.bbox.y0 + axis.bbox.height * 0.65
        annotation.set_position((-12 if near_right else 12, -12 if near_top else 12))
        annotation.set_ha('right' if near_right else 'left')
        annotation.set_va('top' if near_top else 'bottom')
        annotation.set_text(text)
        annotation.set_visible(True)
        axis.figure.canvas.draw_idle()

    def draw_plots(self, tx, ty, tz, roi_mask_all=None, preserve_view=False):
        self.xy_raster.reset()
        self._optical_height_artists = []
        self._xy_raster_status = None
        if getattr(self, '_automation_mode', False):
            return
        view_state = None
        if preserve_view:
            view_state = {
                'XY': (self.canvas.ax_xy.get_xlim(), self.canvas.ax_xy.get_ylim()),
                'XZ': (self.canvas.ax_xz.get_xlim(), self.canvas.ax_xz.get_ylim()),
                'YZ': (self.canvas.ax_yz.get_xlim(), self.canvas.ax_yz.get_ylim()),
                '3D': (self.canvas.ax3d.get_xlim3d(), self.canvas.ax3d.get_ylim3d(),
                       self.canvas.ax3d.get_zlim3d(), self.canvas.ax3d.elev,
                       self.canvas.ax3d.azim),
            }
        saved_scene_zoom = (getattr(self, '_last_3d_fitted_zoom', None)
                            if preserve_view else None)
        roi_active = self._roi_is_active()
        xy_plot_idx = (np.flatnonzero(self.manual_mask) if self.manual_mask is not None
                       else self.active_idx)
        detail_plot_idx = self.active_idx
        roi_plot_idx = None
        if roi_active and self.manual_mask is not None:
            all_idx = np.where(self.manual_mask)[0]
            if roi_mask_all is None:
                roi_mask_all = self._get_effective_roi_mask_cached(
                    tx, ty, tz, matrix_rc=self._matrix_rc_for_current_data())
            roi_plot_idx = all_idx[roi_mask_all[all_idx]]
            detail_plot_idx = self.active_idx
        display_limit = self._display_limit()
        xy_source_idx = np.asarray(xy_plot_idx, dtype=int)
        roi_source_idx = roi_plot_idx
        xy_mode = self.canvas.xy_mode.currentData()
        raster_enabled = True  # Both XY modes use the viewport-aware controller.

        def sample_for_display(source_idx):
            if len(source_idx) > display_limit:
                return spatial_lod_indices(tx, ty, source_idx, display_limit), True
            return source_idx, False

        xy_plot_idx, xy_sampled = (xy_source_idx, False) if raster_enabled else sample_for_display(xy_plot_idx)
        detail_source_idx = detail_plot_idx
        detail_sampled = len(detail_plot_idx) > display_limit
        lod_key = (
            int(self._df_version), int(self._analysis_revision), 'detail',
            int(display_limit), str(self.display_surface_mode),
            tuple(self.transform_pipeline),
        )
        cached = self._lod_cache.get(lod_key) if PERFORMANCE_POLICY.lod_cache_enabled else None
        if cached is not None:
            required, detail_plot_idx = cached
        else:
            required = critical_indices(tx,ty,tz,detail_plot_idx,self.current_coeffs)
            if detail_sampled and self.current_coeffs is None:
                budget = max(1, (display_limit - len(required)) // 3)
                detail_plot_idx = np.unique(np.concatenate((
                    required,
                    spatial_lod_indices(tx, ty, detail_source_idx, budget),
                    spatial_lod_indices(tx, tz, detail_source_idx, budget),
                    spatial_lod_indices(ty, tz, detail_source_idx, budget),
                )))
            else:
                detail_plot_idx = spatial_lod_indices(tx,ty,detail_plot_idx,display_limit,required)
            if PERFORMANCE_POLICY.lod_cache_enabled:
                self._lod_cache.put(lod_key, (required, detail_plot_idx))
        self._last_critical_plot_indices = required
        self._last_xy_plot_indices = np.asarray(xy_plot_idx, dtype=int).copy()
        self._last_detail_plot_indices = np.asarray(detail_plot_idx, dtype=int).copy()
        self._smart_seed_view_indices = {
            'XY': xy_source_idx.copy(),
        }
        if roi_plot_idx is not None and len(roi_plot_idx) > display_limit:
            roi_plot_idx = spatial_lod_indices(tx,ty,roi_plot_idx,display_limit)
        self._last_roi_plot_indices = (None if roi_plot_idx is None else
                                       np.asarray(roi_plot_idx, dtype=int).copy())

        self.last_displayed_points = len(detail_plot_idx) if roi_active else len(xy_plot_idx)
        self._update_import_status_label()

        plot_z_all, z_axis_label, z_short_label = self._get_plot_z(tx, ty, tz)
        from .plotting import color_scale_domains, display_color_limits
        analysis_indices = (xy_source_idx[roi_mask_all[xy_source_idx]]
                            if roi_active and roi_mask_all is not None else xy_source_idx)
        color_cfg = self.cb_color_scale.config()
        scales = color_scale_domains(tx,ty,plot_z_all,xy_source_idx,self.active_idx,
                                     roi_active,color_cfg['mode'],
                                     analysis_indices=analysis_indices if self.n_filtered else None,
                                     color_config=color_cfg)
        active_cmap = scales.get('cmap', 'turbo')
        raw_context_idx = self.active_idx if len(self.active_idx) else xy_source_idx
        self.cb_color_scale.set_data_context(
            display_color_limits(plot_z_all[raw_context_idx]) if len(raw_context_idx) else None,
            'µm' if 'µm' in z_axis_label else 'mm',
        )
        self._shared_color_limits = scales['global_limits'] or (0.,1.)
        self._detail_color_limits = scales['detail_limits'] or self._shared_color_limits
        self._color_scale_domains = scales
        self.canvas.set_color_scale(scales['global_limits'],'全局 · '+z_axis_label,scales['global_flat'],cmap=active_cmap)
        self.canvas.set_color_scale(scales['detail_limits'] if scales['local'] else None,
                                    '当前 ROI · '+z_axis_label,scales['detail_flat'],detail=True,cmap=active_cmap)
        raw_z = tz
        if self.df_raw is not None and len(self.df_raw) == len(tz):
            raw_z = self.get_final_transformed_data(self.df_raw)[2]
        self._selection_plot_data = (tx, ty, plot_z_all)
        actual_display_mode = (getattr(self, 'display_surface_mode', 'raw')
                               if z_short_label != 'Z' else 'raw')
        xy_x, xy_y, xy_z = tx[xy_plot_idx], ty[xy_plot_idx], plot_z_all[xy_plot_idx]
        detail_x = detail_y = detail_z = np.array([])
        if detail_plot_idx is not None and len(detail_plot_idx) > 0:
            detail_x, detail_y, detail_z = tx[detail_plot_idx], ty[detail_plot_idx], plot_z_all[detail_plot_idx]
        roi_x = roi_y = roi_z = None
        if roi_plot_idx is not None and len(roi_plot_idx) > 0:
            roi_x, roi_y, roi_z = tx[roi_plot_idx], ty[roi_plot_idx], plot_z_all[roi_plot_idx]

        axes = [self.canvas.ax3d, self.canvas.ax_xy, self.canvas.ax_xz, self.canvas.ax_yz]
        lbs = [("X (mm)", "Y (mm)", z_axis_label),
               ("X (mm)", "Y (mm)"),
               ("X (mm)", z_axis_label),
               ("Y (mm)", z_axis_label)]
        for ax, lb in zip(axes, lbs):
            ax.clear(); ax.grid(True, linestyle='-', linewidth=0.7, color='#edf0f3')
            ax.set_xlabel(lb[0]); ax.set_ylabel(lb[1])
            if len(lb) > 2: ax.set_zlabel(lb[2])
        # 2D 子图：隐藏上/右边框，坐标轴改浅灰，向方案A的卡片化绘图靠拢
        for ax in (self.canvas.ax_xy, self.canvas.ax_xz, self.canvas.ax_yz):
            ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
            ax.spines['left'].set_color('#d8dee4'); ax.spines['bottom'].set_color('#d8dee4')
            ax.tick_params(colors='#6b7682', labelsize=8)
        # 3D 子图：背景面改浅色、网格变淡
        a3 = self.canvas.ax3d
        # Metrology surfaces are easier to inspect in orthographic projection:
        # wheel zoom stays visually centred instead of drifting with perspective.
        a3.set_proj_type('ortho')
        for pane in (a3.xaxis.pane, a3.yaxis.pane, a3.zaxis.pane):
            pane.set_facecolor('#fbfcfd'); pane.set_edgecolor('#e6eaee'); pane.set_alpha(1.0)
        a3.tick_params(colors='#6b7682', labelsize=7)

        self.canvas.set_titles(actual_display_mode)
        if self.cb_filter.currentIndex() == 4 and actual_display_mode == 'raw':
            self.canvas.title_3d.setText("3D 高斯低通后高度")
            self.canvas.title_xy.setText("XY 高斯低通后分布")

        if len(xy_x) == 0 and len(detail_x) == 0:
            self._configure_projection_hover(
                tx, ty, raw_z, plot_z_all, [], [], z_axis_label)
            set_xy_equal_aspect(self.canvas.ax_xy)
            self._draw_roi_overlays(self.canvas.ax_xy)
            self.canvas.ax_xy.relim()
            self.canvas.ax_xy.autoscale_view()
            if view_state is None:
                self._remember_plot_home_state()
            if view_state is not None:
                self._restore_plot_view_state(view_state)
            self._render_optical_overlay(fit=view_state is None)
            self.canvas.draw()
            return

        sc_params = {'cmap': active_cmap, 's': 14, 'alpha': 1.0, 'edgecolors': 'none',
                     'vmin': self._shared_color_limits[0], 'vmax': self._shared_color_limits[1]}
        if len(xy_x) > 0 and not raster_enabled:
            self.canvas.ax_xy.scatter(xy_x, xy_y, c=xy_z, **sc_params, zorder=2)
        elif len(xy_x) > 0:
            xmin, xmax = np.nanmin(xy_x), np.nanmax(xy_x)
            ymin, ymax = np.nanmin(xy_y), np.nanmax(xy_y)
            padx, pady = max((xmax-xmin)*.05, 1e-6), max((ymax-ymin)*.05, 1e-6)
            self.canvas.ax_xy.set_xlim(xmin-padx, xmax+padx)
            self.canvas.ax_xy.set_ylim(ymin-pady, ymax+pady)
        set_xy_equal_aspect(self.canvas.ax_xy)
        if self.current_coeffs is None:
            self.canvas.ax_xy.xaxis.set_major_locator(MaxNLocator(nbins=2))
        self._draw_roi_overlays(self.canvas.ax_xy, view='XY')
        sc_params = dict(sc_params,vmin=self._detail_color_limits[0],vmax=self._detail_color_limits[1])
        side_indices = {}
        if len(detail_x) > 0:
            self.canvas.ax3d.scatter(detail_x, detail_y, detail_z, c=detail_z, depthshade=False, **sc_params)
            for view, ax, horizontal in (('XZ', self.canvas.ax_xz, tx),
                                         ('YZ', self.canvas.ax_yz, ty)):
                projection_idx = (spatial_lod_indices(
                    horizontal, plot_z_all, detail_source_idx, display_limit, required)
                    if detail_sampled else detail_plot_idx)
                side_indices[view] = projection_idx
                projection_z = plot_z_all[projection_idx]
                ax.scatter(horizontal[projection_idx], projection_z, c=projection_z, **sc_params)
            # Marker-only Line3D stays visible above the fitted-plane collection.
            if len(required):
                self.canvas.ax3d.plot(tx[required], ty[required], plot_z_all[required],
                                     linestyle='None', marker='o', markerfacecolor='none',
                                     markeredgecolor='#c2410c', markersize=7, zorder=9)
        self._draw_roi_overlays(self.canvas.ax_xz, view='XZ')
        self._draw_roi_overlays(self.canvas.ax_yz, view='YZ')

        if roi_x is not None and len(roi_x) > 0 and not raster_enabled:
            roi_params = {
                'c': '#6b7280', 's': 24, 'alpha': 0.72,
                'edgecolors': '#f8fafc', 'linewidths': 0.25, 'rasterized': True
            }
            self.canvas.ax_xy.scatter(roi_x, roi_y, zorder=4, **roi_params)

        # 3D 视图渲染参考平面：原始模式显示最佳拟合平面；去倾斜模式显示残差零平面
        if self.current_coeffs is not None:
            c = self.current_coeffs
            fit_idx = self.active_idx if len(self.active_idx) >= 3 else detail_plot_idx
            fxp, fyp = tx[fit_idx], ty[fit_idx]
            xx, yy = np.meshgrid(np.linspace(fxp.min(), fxp.max(), 10), np.linspace(fyp.min(), fyp.max(), 10))
            if actual_display_mode != 'raw':
                zz = np.zeros_like(xx)
            else:
                zz = c[0] * xx + c[1] * yy + c[2]
            self.canvas.ax3d.plot_surface(xx, yy, zz, color='#3498db', alpha=0.3, edgecolor='none')

        self._last_3d_fit_data = None
        self._last_3d_box_aspect = None
        self._last_3d_fitted_zoom = None
        if len(detail_x) and self.current_coeffs is None:
            # A height-view aspect would compress the Z range and collapse the
            # transverse axis of a vertical wall. Use equal scales for raw XYZ.
            plot_points = np.column_stack((detail_x, detail_y, detail_z))
            lo, hi = plot_points.min(axis=0), plot_points.max(axis=0)
            center = lo + (hi - lo) / 2
            radius = max(float((hi - lo).max()) * .56, 1e-6)
            for axis, midpoint, setter in zip(
                    (a3.xaxis, a3.yaxis, a3.zaxis), center,
                    (a3.set_xlim3d, a3.set_ylim3d, a3.set_zlim3d)):
                setter(midpoint - radius, midpoint + radius)
                axis.set_major_locator(MaxNLocator(nbins=3))
                axis.labelpad = 2
            self._last_3d_box_aspect = (1, 1, 1)
        elif len(detail_x):
            pad_surface_limits(a3, detail_x, detail_y, detail_z)
        if len(detail_x):
            self._last_3d_fit_data = (detail_x, detail_y, detail_z)
            self._fit_main_3d_scene()

        self._draw_temp_selection_overlay(tx, ty, plot_z_all, display_limit)
        self._configure_projection_hover(
            tx, ty, raw_z, plot_z_all, xy_source_idx, detail_plot_idx,
            z_axis_label, side_indices)

        if view_state is None:
            self._remember_plot_home_state()
        if view_state is not None:
            self._restore_plot_view_state(view_state)
            if saved_scene_zoom is not None:
                self.canvas.ax3d.set_box_aspect(
                    self.canvas.ax3d.get_box_aspect(), zoom=saved_scene_zoom)
                self._last_3d_fitted_zoom = saved_scene_zoom
        self._optical_height_artists = [a for a in self.canvas.ax_xy.collections if a.get_zorder() in (1.5,2,4)]
        self._render_optical_overlay(fit=view_state is None)
        self.canvas.draw()

        if raster_enabled and len(xy_x):
            roi_membership = (np.isin(xy_source_idx, roi_source_idx)
                              if roi_source_idx is not None else None)
            filtered_membership = None
            filt_mode = getattr(self, 'xy_filtered_display_mode', 'dimmed')
            if int(getattr(self, 'n_filtered', 0) or 0) > 0 and self.active_idx is not None:
                is_active = np.isin(xy_source_idx, self.active_idx)
                if filt_mode == 'hide':
                    xy_x = xy_x[is_active]
                    xy_y = xy_y[is_active]
                    xy_z = xy_z[is_active]
                    if roi_membership is not None:
                        roi_membership = roi_membership[is_active]
                elif filt_mode == 'dimmed':
                    filtered_membership = ~is_active
            self._sync_xy_filtered_toggle_button()
            self.xy_raster.z_label = z_axis_label
            if len(xy_x):
                self.xy_raster.bind(xy_x, xy_y, xy_z, roi_membership, xy_mode,
                                    z_limits=self._shared_color_limits, cmap=active_cmap,
                                    filtered=filtered_membership)
            self._xy_raster_status = f'Raster 构建中 / 全量显示源 {len(xy_source_idx):,}'
            self._update_import_status_label()
        else:
            self._sync_xy_filtered_toggle_button()

    def closeEvent(self, event):
        rz = getattr(self, "_rz_dialog", None)
        if rz is not None:
            rz.close()
        # Scanner threads belong to automation dialogs, not _task_thread.
        # Keep the parent and all dialog QObjects alive until their threads finish.
        automation = [dialog for dialog in self.findChildren(QDialog)
                      if hasattr(dialog, '_scan_retaining_threads')]
        registered = getattr(self, '_vig_automation_dialog', None)
        if registered is not None and registered not in automation:
            automation.append(registered)
        for dialog in automation:
            try:
                dialog.close()
            except RuntimeError:
                pass
        scanning = any(bool(getattr(dialog, '_scan_retaining_threads', ()))
                       or getattr(dialog, '_scan_thread', None) is not None for dialog in automation)
        has_running = (
            scanning or self._task_thread is not None
            or bool(getattr(self, '_retaining_threads', None))
            or getattr(self, '_composite_running', False)
        )
        if has_running:
            self._closing_after_task = True
            self._pending_sigma_reanalysis = False
            self._cancel_background_task()
            for _thread, worker in list(getattr(self, '_retaining_threads', ())):
                worker.cancel_event.set()
            self._show_status("正在安全取消后台任务，完成后将自动关闭窗口…")
            event.ignore()
            return
        self.canvas.shutdown_layout()
        self._window_destroyed = True
        if hasattr(self, 'xy_raster'):
            self.xy_raster.shutdown()
        super().closeEvent(event)

    def _restore_plot_view_state(self, state):
        self.canvas.ax_xy.set_xlim(state['XY'][0]); self.canvas.ax_xy.set_ylim(state['XY'][1])
        self.canvas.ax_xz.set_xlim(state['XZ'][0]); self.canvas.ax_xz.set_ylim(state['XZ'][1])
        self.canvas.ax_yz.set_xlim(state['YZ'][0]); self.canvas.ax_yz.set_ylim(state['YZ'][1])
        xlim, ylim, zlim, elev, azim = state['3D']
        self.canvas.ax3d.set_xlim3d(xlim); self.canvas.ax3d.set_ylim3d(ylim)
        self.canvas.ax3d.set_zlim3d(zlim)
        self.canvas.ax3d.view_init(elev=elev, azim=azim)

    def _fit_main_3d_scene(self):
        _, self._last_3d_fitted_zoom = fit_surface_box_to_canvas(
            self.canvas.ax3d, *self._last_3d_fit_data,
            max_zoom=MAIN_3D_SCENE_ZOOM, min_z_ratio=0.18,
            horizontal_padding_px=14, vertical_padding_px=10,
            box_aspect=self._last_3d_box_aspect)

    def on_3d_canvas_resize(self, event):
        """Refit the default 3D scene when its card or focus mode is resized."""
        data = getattr(self, '_last_3d_fit_data', None)
        if data is None or getattr(self, '_fitting_3d_canvas', False):
            return
        self._fitting_3d_canvas = True
        try:
            self._fit_main_3d_scene()
            event.canvas.draw_idle()
        finally:
            self._fitting_3d_canvas = False

    def update_plots_only(self, preserve_view=True):
        if self.df_raw is None or self.active_idx is None:
            return
        tx, ty, tz = self.get_final_transformed_data(self.df_raw)
        analysis_z = getattr(self, '_analysis_z_full', None)
        if analysis_z is not None and len(analysis_z) == len(tz):
            tz = analysis_z
        roi_mask_all = None
        if self._roi_is_active():
            roi_mask_all = self._get_effective_roi_mask_cached(
                tx, ty, tz, matrix_rc=self._matrix_rc_for_current_data())
        self.draw_plots(
            tx, ty, tz, roi_mask_all=roi_mask_all, preserve_view=preserve_view)

