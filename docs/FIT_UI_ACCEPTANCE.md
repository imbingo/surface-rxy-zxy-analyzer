# 三维拟合交互验收

基线 d94b04fb62febda6238987cd6ce70e15d31a8d12，依赖 #23。依据 [交互定稿](https://github.com/imbingo/surface-rxy-zxy-analyzer/pull/23#issuecomment-8120767918) 与 [真实高度补充](https://github.com/imbingo/surface-rxy-zxy-analyzer/pull/23#issuecomment-8120948141)。

验收范围
- 三页自由切换，主控连续发送，单面质量、双面比较、三球心与双镜建系。
- 可见且选中才参与计算、转换、导出和 Recipe 目标。切换工件系隔离缓存，草稿不改变已应用系。
- 结果页区分拟合与转换、统计与绘图，固定轴逆转有条件显示。回放旧流程。
- 多面形貌默认及复位均用坐标高度、实际高度、原始 Z、1×、展开 0。检查三层四视图与非真实状态。
- 验证长名称、极小值与双轴大角度，浅深主题和高 DPI，特别检查 960×600 逻辑窗口。

仅本分支开发。等待新 READY 后进行独立评审，不合并、不发布。
