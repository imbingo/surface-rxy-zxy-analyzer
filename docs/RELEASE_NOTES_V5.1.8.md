## V5.1.8 正式版更新说明

### 1. VIG 像面算法升级（配套 VIG 像面扩展 V1.5.0）
- **将 low 表面高阶面型 `z_low` 耦合进像面 `z_img`**：
  - 对输入的绝对高度 `z_low` 先做一阶平面拟合，去除倾斜与平移后保留高阶面型残差；
  - 像面高度升级为 `z_img = z_low(去一阶) + (t_low + VIG_low + t_mid/2) − img_principle_z − f_img`，并同步输出 `z_img2low = z_img − z_low(去一阶)`；
  - 最终平面拟合（`Rx / Ry / Z / RMS / 3σ / P97/2`）、像面分布图与 VIG 自动化汇总指标均基于耦合后的 `z_img`。
- **完整保留现有加速与高级数据处理**：继续保留唯一键去重 + 向量化批量 NumPy 光线追迹、双向最近邻 XY 匹配、三层膜厚 `correspondence` 点组复用、点级诊断与全视图 Colorbar 控制，计算速度无任何回退。
- **新增可选 `z_low` 文件槽与三层 `Z-Down` 自动回退**：
  - VIG 像面扩展新增可选 **`4. low 表面高度 z_low`** 数据槽；
  - 若留空不写入，系统将自动从三层厚度文件的 **`Z-Down`** 列提取下探头高度（共享同一套滤波 / ROI / 删点掩码，点对点 100% 对齐）去一阶平面后作为 `z_low` 输入；
  - 若既未写入 `z_low` 且三层文件不含 `Z-Down` 列（如旧版 3 列 XYZ 文件），则优雅退化为 `z_low = 0` 兼容旧数据；
  - VIG 导出 CSV 与工作组明细同步新增 `z_low_um`、`z_img_um`、`z_img2low_um` 列，报告表头清晰标注 `z_low` 来源。

### 2. 主控交互增强
- **框选删点支持键盘 `Delete` 快捷键**：在 XY / XZ / YZ 视图框选测点后，直接按键盘 `Delete` 即可立即删除选中测点，并完整接入 `Ctrl+Z / Ctrl+Y` 撤销重做历史；光标位于任意文本/数值输入框内时优先保留文字编辑行为。

### 升级方式
- **主程序**：下载 `SurfaceRxyZxyAnalyzer_Setup_V5.1.8.exe` 直接运行，支持从 `V5.1.7` 及更早正式版原地覆盖升级。
- **VIG 像面扩展（推荐同步升级）**：下载 `SurfaceAnalyzer_VigImageExtension_Setup_V1.5.0.exe` 运行安装，重启主程序生效。
