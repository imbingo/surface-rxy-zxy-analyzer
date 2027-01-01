# 模块 v1
create_module(host) 返回模板所列属性、侧栏和面板构建器、状态、空闲回调及导出动作。UI 线程读取 processed_layer_snapshot() 获得当前有效点的只读 x,y,z（mm）、sampled、来源、质量与处理记录。后台忙、数据不足、紧凑大矩阵不可用时抛 ValueError。禁止把抽样当全量。
run_task 的工作函数接收 progress(百分比,文字) 与 cancel_event。通过 host.TaskCancelled 取消。参数由 settings_value 和 set_setting 按插件隔离。
polynomial_fit_v1 的 fit_polynomial(x,y,z,order) 取 1 至 3 阶，相同长度有限一维数组，退化时 ValueError。powers 与只读 coefficients 对应中心归一化 XY 的幂次及 Z 系数。physical_coefficients 和 centered_coefficients 按 (i,j) 索引，分别使用原坐标与减中心的坐标。evaluate_polynomial(model,x,y) 稳定求值。sse_mm2 是垂直残差平方和，point_count 为点数。
示例二阶新增解释率为 100×(1−SSE₂/SSE₁)，一阶 RMS ≤ 1e-9 µm 时未定义。θ 从 +X 朝 +Y，模 180°，低幅值不报告。方向阈值需要按重复性设定。MockHost 仅为示例回放固定值，不能验证数值或正式导出。
