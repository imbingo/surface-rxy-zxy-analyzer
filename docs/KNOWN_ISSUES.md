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
