# 按任务定位代码和测试

[返回开发入口](PROJECT_OVERVIEW.md) · 默认实现路径相对 `surface_analyzer/`，测试相对仓库根目录。每行给出起点，改动跨层时补测调用方。

| 用户看到的问题 | 代码入口 | 优先回归 |
|---|---|---|
| 实测与拟合混算、支持域预览 | `generic_fit/surface_math.py`、`measured_models.py`、`support_domain.py`、`surface_preview.py` | `tests/test_measured_models.py`、`tests/test_surface_math.py` |
| 主界面、主控导航、任务状态 | `app.py`、`widgets.py` | `tests/test_workspace_navigation.py` |
| 文件导入、列映射、Zygo XYZ | `mixins/data_io.py`、`mixins/instrument_text_reader.py`、`mixins/point_reader.py` | `tests/test_v472.py`、`tests/test_data_scale.py` |
| 矩阵缺测、分隔符、基恩士表头 | `mixins/matrix_reader.py`、`mixins/data_io.py` | `tests/test_vr_prefix_import.py` |
| PLUX、菲索 ASC、DATX | `readers/plux.py`、`readers/fizeau_asc.py`、`readers/datx.py` | `tests/test_v519_readers_and_workspace.py` |
| 光学底图、坐标映射、图像解码 | `optical_tools.py`、`optical_overlay.py`、`image_decoding.py` | `tests/test_optical_overlay.py` |
| 图像定位、识别、双 Mark、重放 | `image_location_tools.py`、`image_recognition.py`、`image_location_recipe.py` | `tests/test_image_location.py` |
| ROI 选区、Rz、姿态、删除 | `mixins/roi.py`、`roi_geometry.py`、`roi_tools.py`、`edit_history.py` | `tests/test_roi_shapes_and_rz.py` |
| 滤波、单层指标、显示口径 | `analysis_core.py`、`mixins/analysis_controller.py`、`display_metrics.py` | `tests/test_headless_core.py`、`tests/test_roi_color_domains.py` |
| 工作组、ZIP、切换文件 | `mixins/file_workspace.py`、`file_workspace.py`、`workspace_cache.py` | `tests/test_workspace_cache.py`、`tests/test_file_workspace.py` |
| 膜厚扣减、匹配、复用 | `mixins/gap.py`、`gap_core.py`、`thickness_correspondence.py` | `tests/test_gap_registration.py`、`tests/test_thickness_vig_correspondence.py` |
| 平行度、阶差 | `mixins/parallelism.py`、`parallel_core.py` | `tests/test_headless_core.py`，再用两已知平面验证 |
| VIG 自动化、单层报告 | `vig_automation.py`、`vig_automation_dialog.py` | `tests/test_vig_automation.py`、`tests/test_vig_source_reports.py` |
| VIG 像面扩展 | 仓库根目录下 `extensions/vig-image/engine.py`、`extensions/vig-image/module.py` | `tests/test_vig_engine.py`、`tests/test_vig_matching_diagnostics.py` |
| 特征写入、三维拟合与建系 | `module_extensions.py`、`mixins/analysis.py`、`generic_fit/module.py`、`generic_fit/engine.py`、`generic_fit/alignment.py` | `tests/test_generic_feature_workspace.py`、`tests/test_generic_plane_fit.py` |
| 特征质量、文本矩阵全量回读 | `generic_fit/quality.py`、`generic_fit/matrix_leveling.py` | `tests/test_feature_quality.py`、`tests/test_generic_feature_workspace.py` |
| 多面形貌、投影、独立色标（V5.2.0 试用） | `generic_fit/multisurface.py`、`generic_fit/module.py` | `tests/test_multisurface.py`，检查双投影和四视图 |
| 通用色标、XY 绘图 | `color_scale_widget.py`、`plotting.py`、`rendering/controller.py` | `tests/test_color_scale_controls.py`、`tests/test_shared_color_scale.py` |
| 单层、组合、特征 Recipe | `mixins/recipe.py`、`composite_recipe.py`、`generic_fit/workflow.py` | `tests/test_feature_workflow.py`、`tests/test_thickness_vig_correspondence.py` |
| 无界面分析、指标报告 | `recipe_engine.py`、`mixins/reporting.py` | `tests/test_recipe_engine.py`、`tests/test_report_layout.py` |
| 大数据、取消、退出 | `workers.py`、`task_control.py`、`qt_worker_lifecycle.py` | `tests/test_v518_stability_and_ux.py` |

## 怎样用这张表

例如用户说“Zygo 能显示但加不了平面”。先在 `mixins/data_io.py` 查输入语义、点距和映射，再跟到 `module_extensions.py` 的快照接口、`mixins/analysis.py` 的准入条件和 `generic_fit/module.py` 的 `add_current`。比较写入前后 XYZ 数组，不能只看按钮可用。

扩展开发先查[格式扩展接口](FORMAT_EXTENSION_API.md)和[模块扩展接口](MODULE_EXTENSION_API.md)。通用三维拟合从 V5.1.9 起内置，优先查 `generic_fit/`。构建、选择测试和验收命令统一维护在[维护与发布](MAINTENANCE.md)。

[空间滤波评估](SPATIAL_EVALUATION.md)使用 `surface_analyzer/spatial_dialog.py` 和 `surface_analyzer/spatial_evaluation.py`，回归见 `tests/test_spatial_evaluation.py`。

### 当前姿态平移归零

- `origin_shift.py` 负责有效范围、手工与智能 ROI、光学区域和抽样回读。固定平移在 `pose_operations.py` 中解析并参与仿射累积。
- `native_plane.py` 分块记录有效边界，`matrix_panel.py` 使用边界平移并保存版本化视图。普通点云使用处理历史，紧凑矩阵单独存储平移前后的姿态和 ROI。
- 验证覆盖 `tests/test_origin_shift.py`、`tests/test_spatial_evaluation.py`、`tests/test_plux_stream.py` 和 `tests/test_export_origin.py`。
