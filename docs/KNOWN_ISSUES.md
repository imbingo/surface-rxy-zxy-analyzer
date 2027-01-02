# 故障记录与排查手册

[返回开发入口](PROJECT_OVERVIEW.md) · 状态按[版本基线](PROJECT_OVERVIEW.md)记录。复现前核对构建号。修复证据只覆盖列出的场景。

## 已在试用构建验证

| 症状与触发 | 根因及修复位置 | 复测方法 |
|---|---|---|
| 膜厚扣减后切回源文件，再点膜厚结果闪退 | 内存结果的 absolute_raw_df 为空，缓存恢复时访问 columns。[6b0bc5a](https://github.com/imbingo/surface-rxy-zxy-analyzer/commit/6b0bc5a4fb5daf6492b063c5ad5cc5a04a1739e9) 在 mixins/file_workspace.py 改用可用点表并补恢复失败回退 | 两个源面生成结果，往返点选，核对 XYZ 和活动行。再注入坏快照确认回退。见 test_workspace_cache.py |
| 图像定位收起后 ROI 中间空白 | Qt 外层布局保留展开时的 heightForWidth。同一修复在 image_location_tools.py 刷新相关布局项 | 展开、切换双 Mark、收起、清除光学图，检查首组高度和位置。见 test_image_location.py |
| Zygo XYZ 有效点能在主控显示，写入平面被拒 | 已校准的 pixel_xy 仍被原始格式校验拦截。[0d29808](https://github.com/imbingo/surface-rxy-zxy-analyzer/commit/0d298086aab193a3884cd6d87dd98d36cc26befb) 调整 mixins/analysis.py 的通用写入路径 | 用 Format 1 合成文件分别写入平面与测点集，逐点核对主控有效 XYZ。见 test_generic_feature_workspace.py |
| 抽样的 PLUX、ASC、DATX 在写入平面或转换时可能误走文本回读 | 同一提交在 generic_fit/module.py 的 replayable 检查来源与文本元数据 | 普通文本矩阵仍能全量回读。仪器网格按当前有效点处理，查抽样提示。见 test_multisurface.py |

## 已有兼容路径和排查边界

- **Sensofar stack.tif**。曾遇到 RGB 三通道各 8 位、SampleFormat=3 的异常标记。检查 `image_decoding.py` 对分条、长度和布局的验证。只有符合兼容条件才按 RGB8 解码。不要全局接受截断图片。光学图不能充当高度矩阵。
- **报告路径过长**。历史案例中长网络路径触发文件不存在错误，缩短后成功。先核对完整目标名、父目录、访问权限和短路径对照。未据此确认所有路径均已兼容。
- **大矩阵与切换变慢**。检查采样元数据、缓存预算、源文件变更、Recipe 差异和任务进度。区分正常缓存淘汰、读取失败与界面无响应。保留缺测行列，避免压缩网格改变光学定位。
- **定位故障与数据缺失**。有条纹只能证明图像有灰度变化。检查高度 No Data、原厂遮罩和当前分析选区。缺测高度不得按零处理。

## 新增记录模板

每条写明版本或提交、最短复现步骤、预期与实际、证据、根因或待验证假设、修复范围、回归文件及剩余风险。不要写入客户数据或内网地址。


## 启动阶段停留在“初始化绘图与分析工作区”

该提示原先覆盖整个窗口构建、内置及外部模块构建、主题应用和画布初始化。这些步骤同步执行；原实现缺少阶段耗时，未返回的调用不会产生 startup_error.log，因此仅凭提示不能定位实际阻塞函数。

本轮在隔离环境检查了干净配置、安装 VIG 和保留深色及失效布局配置的启动，未复现持续卡死。已确认主题重复应用及平行度空白画布同步绘制会增加主线程工作量，调整为主题统一应用一次及排队重绘。尚不能据此确认用户电脑持续卡死的完整根因。

启动增加细分提示及诊断日志，保存于 %LOCALAPPDATA%/SurfaceRxyZxyAnalyzer/logs/startup-进程号.log。日志记录版本、源码提交、阶段及耗时；同一步超过 15 秒自动重复记录所有线程的 Python 堆栈。READY 表示已进入事件循环并完成启动计时回调。FAILED 记录启动异常。日志失败不阻止正常启动，不强制终止卡住进程，不修改用户测量文件或已有设置。

回归入口 tests/test_startup_diagnostics.py，覆盖阶段与异常日志、模拟阻塞堆栈、真实窗口首帧响应及扩展与旧配置。源代码启动和打包后的启动分别验证，不能用干净环境通过替代用户环境的根因确认。


主题回归还检查到全局 setStyleSheet 会同步触发大量 StyleChange，原过滤器可能在全局重设期间对子控件再次执行 setStyleSheet。现对全局调色板及样式应用加过滤器重入保护，内容相同的全局样式不再重新设置。

**已确认的 Windows 实机根因与 V5.2.0.1 修复**：
1. 实机 `startup-*.log` 确认在 `构建分析界面` 阶段阻塞 84.875s，堆栈指向 `app.py` 的 `_refresh_recent_files_menu()` 对历史 `recent_files` 同步调用 `Path(p).is_file()`；当其中包含断连的 SMB 共享盘或离线映射盘时触发系统长时间超时。现已移除启动期与菜单构建期的所有文件系统访问，并对异常历史记录做纯字符串过滤；点击最近文件改为在后台线程完成路径解析与可访问性探测（支持取消、超时、不污染工作区状态及一键移除失效记录）。
2. 审查发现 `faulthandler.dump_traceback_later(repeat=True)` 在活跃 Python 导入期间触发超时存在 CPython 3.12 无锁遍历帧栈导致的 `SIGSEGV` 风险；现改为基于 `Condition` + `monotonic()` 阶段计时的后台守护线程在锁外通过 `sys._current_frames()` + `traceback.walk_stack()` 安全抓栈（不触发 `linecache` 磁盘读取、不阻塞 `mark()`/`close()`），仅在尚未启用时接管 `faulthandler.enable()`，并保护活跃进程日志不被轮转清理。技术限制：该 Python 监控线程需获取 GIL，无法捕获长期不释放 GIL 的原生 C/C++ 卡死。
3. 优化启动与升级稳定性：将应用级 `app.setStyleSheet` 提前至构建子控件前、合并主窗口重复 `setStyleSheet`、移除 `GapMatchCanvas` / `ParallelismCanvas` 隐藏态同步 `draw()` 与 `get_renderer()`（首次显示时补算并重绘）、安装脚本 `SurfaceRxyZxyAnalyzer.iss` 改为事务式 `_internal` → `_internal.prev` 备份切换与失败回滚、`main.py` 按 `min(4, cpu_count)` 设置 `OPENBLAS_NUM_THREADS` 默认上限。
4. 版本号规范：正式版保留三位版本号（`Vx.y.z`，`channel=stable`），四位版本号（如 `V5.2.0.1`，`channel=trial`）用于测试试用构建，正式更新渠道拒绝四位试用版本。回归见 `tests/test_startup_diagnostics.py` 与 `tests/test_update_check.py`。



## PR #28 矩阵导入回归（源码）

- 导入带前置说明和坐标标签的基恩士高度矩阵时，全量读取路径漏传候选布局数，行数一致时也缺少跳行提示。由 text_grid 传入候选数，在 ordinary 保留跳行提示，行数不符时优先显示偏差。回归见 tests/test_v4_api.py 的 test_keyence_style_height_matrix_skips_metadata_and_coordinate_labels。
- 带引号 CSV 的流式抽样测试曾依赖旧默认模式。tests/test_v460.py 的 test_quoted_matrix_keeps_streaming_stride_sampling 现显式选择 sample，默认仍全量导入。

## 判定规格记忆与投影查点（源码）

- 在文件 A 修改单层规格再切到已查看的 B，旧文件配方曾覆盖当前上限。现在工作区切换、缓存恢复和工作区报告均使用当前规格。确认判定对话框后，单层显示选择和各模块上限一起保存在当前用户配置中，留空和零分别保存。主动加载含规格的单层 Recipe 会更新记忆。旧版 judgment/spec 缺少独立单层设置，首次升级需重新确认。回归见 test_file_workspace.py 和 test_v507.py。
- 快捷键后切换焦点，绘图库可能仍记录 Ctrl。临时查点改为按 Qt 鼠标事件判断，仅单独按住 Ctrl 且没有按下鼠标键时触发。松开 Ctrl 或窗口失焦清除临时提示。手动开启的点查询仍可按 Esc 关闭。回归见 test_point_query_layout.py。

## 空间滤波评估 · PR #28 第一轮复核

- 三图平移后，网格外的负坐标曾读到对侧高度。现按实际网格的左闭右开范围检查坐标和索引，空值及越界显示“网格范围外”。
- 不支持的预设或自定义波长曾覆盖当前摘要并跳回原始行。跳过详情现单列，计算失败时保留已选档位和应用状态。
- 主控副本仍在计算时关闭父窗口，曾绕过副本后台线程的退出流程。现在副本沿用父窗口配置，父窗口等副本取消并完成关闭后再退出。
- 旧矩阵缺少 source_grid 时，全幅曾随 ROI 缩小。现按原始行列和轴间距还原，缺少标定且仅有局部点时停止评估。
- 抽样文件回读在后台校验文件状态并沿用高度层。色阶只取有限值。应用普通主控沿用 update_analysis 的历史记录，Ctrl+Z 一步撤销。
- 回归见 tests/test_spatial_evaluation.py，覆盖真实副本后台任务关闭、文件变化、撤销重做、全幅尺寸和预览交互。

## V5.2.0.2 Windows 全量回归

960×600 下通用三维拟合结果页的五个操作按钮挤在一行会产生横向滚动。将转换和送回主控放在第一行，网格插值、多面运算、基准传递放在第二行。回归见 test_generic_feature_workspace.py 的 test_visibility_targets_frame_draft_and_measurement_reset。历史测试同时明确指定单遍抽样模式、七项指标布局和跨文件报告沿用主控判定规格的行为。

## 抽样 PLUX 中心归零后的精确 ROI

旧版将中心归零与其他姿态一起拦截，框选后仍提示全量导入。现在按主控抽样点集的包围盒确定原点，再用归零后的坐标筛选原始矩阵。不能用原始全幅中心替代，步距可能跳过边缘。150 万有效点限制仍按选区内原始有效点计算。状态栏优先使用实际分析步距。回归见 test_spatial_evaluation.py 的 test_plux_preview_and_apply。

### V5.2.0.3 当前姿态归零与四视图恢复
- 大坐标贴边 ROI 归零、绕偏心原点旋转矩阵再归零时，舍入误差可能使边缘测点落在范围外。保留平移前的坐标尺度，矩阵统计、预览与空间评估共用边界判断。复查 test_large_offset_edges 和 test_rotated_matrix_shift_edges。
- 旧矩阵视图中的自动归零可撤回，重新应用旋转时不再隐式附加。回读期间修改删点掩膜会使旧任务结果失效。
- 放大单视图后调整窗口、恢复四格或复位时，结果栏可能改变可用高度。重新布局后按当前画布适配相机，复查 test_zoom_without_reset。

### 拟合支持域切入微孔

矩阵测点只按最近像元判定时，孔内贴边位置可能命中有效像元。按原行列检查包围像元，禁止使用抽样后压缩的拓扑编号。散点三角网也需防止跨越缺角。用 test_ring_hole_local_concave 和 test_original_pixel_ids_and_source_replay 验证。

### 光学搜索原图裁剪的整数类型

部分 Pillow 版本会对非 Python int 的裁剪坐标调用 Decimal，导致 NumPy 整数触发 TypeError。保留原来的向下、向上取整和边界限制，仅在调用 crop 时转为内置 int。回归用例 test_native_external_pixels_not_display_thumbnail。
