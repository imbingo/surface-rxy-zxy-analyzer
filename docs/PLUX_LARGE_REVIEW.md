# 主控统一矩阵分析 · PR #28 复核单

基线 f91bcb26，决策见 [AG #8208358500](https://github.com/imbingo/surface-rxy-zxy-analyzer/pull/28#issuecomment-8208358500)。本轮仅源码。

## 操作

- 在主控「文件导入 / 显示策略 → 分析抽样」设置矩阵模式。沿用拖入、追加、扫描和最近文件入口。普通 CSV/TXT/DAT/Excel 使用高度矩阵布局。不要将灰度 CSV 当作高度。
- 自动与全量均不降低计量点数。有效数 ≤1,500,000 且预计展开内存不超过可用预算，走原有 XYZ 工作流。更大或展开预算不足时，保留矩阵在主控绘图区域分块计算。矩阵本身也放不下时终止，释放内存或显式选抽样重读。抽样沿用原有步距与上限。未保存矩阵模式的旧 Recipe 保留原策略。
- 大矩阵在主控四图上方调 Rz（局部原点）、中心归零、反转 Z，点击应用恢复全幅。在 XY 内左键拖动选一个矩形、右键查点、滚轮缩放。红蓝标记对应当次有效点 Z 极值。XZ/YZ 显示 1536 桶包络，XY 按视口读取，3D 为显示预览。测量取全部有效点。
- 大矩阵仅提供上述操作。滤波、删点、高阶、报告、Recipe 重放、发送到其他模块需选抽样后重读或单独导入较小区域。小 ROI 自动展开留到下一阶段。大文件切回会核对指纹并重读。旧数据和新候选数据可能短暂共存，禁止将大矩阵存入工作组 LRU。

## 代码与计量

1. matrix_source.py 统一四类来源，native_plane.py 负责行列仿射、单位和分块算法。PLUX 保留原始 float32 µm，分块转 float64 后乘 0.001。ASC/DATX 已换算到 mm，保持 float64，独立保留光学区原点与范围。普通高度矩阵默认左下原点，行自上向下，Pitch 可各自设置。带单位的坐标标签如 Y/X(mm) 或显式勾选真实轴才采用等间距坐标。手动无单位按 mm。纯空白分隔无法表达没有占位符的缺列，请用 NaN 或带分隔符的空字段。
2. 矩形在姿态坐标内精确判定。中心矩合并与病态 QR 求 Z=aX+bY+c，Rx=atan(b)，Ry=atan(-a)。TTV 为当前参与点 Z 极差；PV/RMS 取法向残差；3σ 取总体 Z 标准差。高度与残差极值分开保存，同值按原始行列顺序。没有自动滤除孤立异常或添加默认低通。RMS 可在单层指标设置中开启，旧显示配置沿用原选择。
3. matrix_panel.py 使用宿主任务生命周期。高度完成先展示，随后异步计量，最后加载 PLUX 光学层。ASC/DATX 的强度预览在读取器内完成。文本无行数声明时两遍按行读取，Excel 仍依赖工作表解析。光学只辅助显示。首版大矩阵不向 df_raw 写入抽样替身。

## AG 验收

- 运行 tests/test_matrix_source.py、tests/test_native_plane.py、tests/test_plux_stream.py、tests/test_v472.py、tests/test_optical_overlay.py、tests/test_v476_csv_integrity.py、tests/test_data_scale.py。额外设置 PLUX_LARGE_TEST=1 运行大尺寸抽样路径。运行 python main.py --check-v519。
- 检查 ASC 非零相位起点与更大的强度区、DATX 长度与 Fringes 单位、PLUX 缺失/损坏光学层、空值首列、有效零值、不同 Pitch 和坐标标签。比较展开与原生指标。复核窄 ROI 的病态条件、包络、旋转后边界点及平面退化。
- 复核从大文件切回小文件时不能拦截新文件映射。测试导入失败、取消、关闭、文件变化、过期任务及菜单和快捷键绕过。确认大文件发送与导出无法拿到上一文件数据。
- Windows 16 GB 本地 SSD 实测目标首屏 ≤10 s、全量 ≤30 s、峰值 ≤4 GiB。共享盘、Windows Defender、含大光学层、各文本格式、工作组多文件切换单列。Linux 合成数据不代替实机验收。

## 第三轮复核（AG #8211605478）

- 负间距保持测量坐标，底图范围按升序存放，默认方向随 X/Y 间距符号修正。用非对称外部图核对四角，不能只检查范围。
- VR 文本与 Excel 的仪器声明行数与实际行数分别记录，手填行数仍严格校验。保留手动起点缺测行、源单位及标定信息。普通矩阵展开交给主控映射换算单位，原生计算仍用 mm。
- 检查 Excel 物理轴只读数组、文本 Pitch 元数据、尾分隔符、末尾空行和越界起点。紧凑模式验证滤波、姿态、快捷保存入口，光学失败或取消不自动重试，失败回滚复核 3σ。复核 PLUX 层号、元信息与格式名。
- 固定追加历史回归命令（仓库根目录，Qt 无桌面环境使用 offscreen）：

```sh
python -m pytest -q tests/test_v455.py tests/test_v461.py tests/test_vr_prefix_import.py tests/test_v455_import_hotfix.py
```

其中五项专测抽样行为的用例显式选择 sample，保留原断言。auto/full 的全量行为另见 test_matrix_source.py 和 test_plux_stream.py。实机性能与真实仪器导出仍按上方清单验收。
