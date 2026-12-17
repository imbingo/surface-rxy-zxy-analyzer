# 维护与发布

**[做之前必读 · 每次更新先确定试用或正式发布](../AGENTS.md)**

需要 EXE 时默认快速试用，只有明确要求正式发布才允许勾选 Publish。当前 Windows release 手动运行即使不勾选 Publish 也会执行完整验收。快速流程尚未接入时，使用不发布模式并说明耗时差异。文档规定的目标时间不代表现有工作流已经达到。

日常使用 Change checks、Nightly Windows regression、Windows release。产品版本继续由 surface_analyzer/version.py 管理。无需为每次更新复制 YAML。

## 日常开发

接手任务先看[项目概览](PROJECT_OVERVIEW.md)和[模块地图](MODULE_MAP.md)。变更完成后按 [AGENTS.md](../AGENTS.md) 同步相应说明，并用当前分支核验相对链接、测试文件和示例命令。

向 main 提交 PR，更新 PR 时自动取消旧的检查。直接推 main 仍有旧专项检查，新流程依靠 PR 和每晚回归，避免合并后再重复一遍。手动运行 Change checks 可随时跑完整测试。只有发布脚本、安装配置等改动的 PR 才额外试装，PR 无发布权限。

在仓库根目录使用已装 requirements-dev.txt 的 Python。以下命令分别预览与 main 的差异范围、测试指定路径、全量测试。指定路径支持未提交的文件。--base 只比较已提交的版本。

```
python scripts/ci_plan.py --base origin/main
python scripts/ci_plan.py --run surface_analyzer/image_location_tools.py
python scripts/ci_plan.py --run --full
```

路由表在 scripts/ci_plan.py。文档修改跳过 Windows，直接改测试文件运行该文件，已登记模块取相关测试并集。公共模块、未知路径、删除测试或差异读取失败都跑全量。图像、主题等相关 PR 会生成实际 Qt 截图，可在 checks-0 附件核对。新模块先全量，确认影响范围后再加入路由。新增用例按 tests/test_*.py 命名。

## 耗时与排障

每天香港时间 02:27 计划全量运行，实际开始时间以 GitHub 排队为准。按文件从耗时最长开始，依次放入预计耗时最短的组，最多六组。首轮参考 Actions 49129356991 各文件日志时间差，后续优先读取成功的 main 全量运行缓存。缓存只包含耗时，不能跳过任何测试。新文件按 15 秒预估。检查摘要列出范围与估时，各组上传 results.xml、耗时和截图，日志列出最慢的 15 项。单测试 240 秒上限，Windows 测试任务 35 分钟上限。若某一文件长期拖慢整组，先拆该测试文件，再调整并行数。

## 完整验收与正式发布

1. 在 main 上打开 Windows release → Run workflow。默认不发布，生成试装附件。要正式发布，在启动时勾选 Publish 并填写说明。两个模式均完整回归。试装和正式运行分别编号，不跨运行复用二进制。
2. 同一轮内回归与打包并行。Windows 执行真实界面截图、打包自检、全新安装、覆盖 GitHub Latest 主包、卸载及用户数据保留验证。缺少旧包或其 SHA-256 会停止。附件 candidate 含主程序、VIG、清单和报告。下载后再次核验版本、来源、构建号、两份安装包散列及验收结果。
3. 仅手动选择发布、main 仍指向该提交且检查成功时才发布同一份附件。标签格式为 v产品版本-build-运行序号.运行ID。版本标签悬停查看 Build 与提交。版本号相同的安装包可手动覆盖安装，现有在线更新比较规则未变。
4. 遇到基础设施错误优先 Re-run failed jobs。单独重试发布会读取同一轮通过的附件，不重打包。打包任务重试会替换本轮附件，保留同一运行编号，具体字节以清单散列为准。发生部分发布时先查看已有标签及附件，避免覆盖。源码修改需新运行。发布后检查 Latest、安装包 SHA-256、主界面版本提示及下载表。

旧自动化入口见 [历史工作流索引](WORKFLOW_INDEX.md)。旧版专用脚本只为追溯保留。主版本升级时同时复核安装脚本和打包自检兼容性。

## 第二阶段维护入口

| 修改内容 | 唯一实现或入口 | 优先验证 |
| --- | --- | --- |
| 单层拟合、滤波、姿态 | `analysis_core.py`，姿态几何在 `pose_operations.py` | `test_headless_core.py`、`test_v4_api.py`、`test_roi_shapes_and_rz.py` |
| 主控缓存和异步调度 | `mixins/analysis_controller.py`，选点快照在 `mixins/analysis.py` | `test_performance_engine_v470.py` |
| 配准、膜厚扣减、平行度 | `gap_core.py`、`parallel_core.py` | `test_gap_registration.py`、`test_composite_workflow.py`、`test_vig_automation.py` |
| 导入 | `mixins/data_io.py` 分派到同目录的 `matrix_reader.py`、`point_reader.py`、`instrument_text_reader.py` | `test_vr_prefix_import.py`、`test_v476_csv_integrity.py`、`test_v519_readers_and_workspace.py` |
| 通用三维拟合 | `surface_analyzer/generic_fit/` | `test_generic_plane_fit.py`、`test_feature_quality.py` |

核心计算禁止导入 Qt、绘图和窗口模块。取消与超时统一使用 `task_control.py`。组合 Recipe 与 VIG 仍由桌面工作区处理文件、重放单层操作并生成报告。膜厚批算使用本组私有记录，配准会更新其中的偏移，调用前不要传入共享工作区的可变记录。只取计算结果时跳过界面回填。

旧三维拟合扩展源码目录仅提供导入兼容。需要面向旧主程序制作独立包时使用 `scripts/build_module_extension.ps1`，安装脚本从内置目录取完整实现。直接复制兼容目录到旧主程序会缺少实现。新增模块时同步检查安装脚本文件列表。

## 第三阶段 · 无界面 Recipe 引擎

入口为 `surface_analyzer.recipe_engine.run_recipe`。使用当前版本导出的完整单层参数快照，或内含这些快照的平行度、膜厚组合 Recipe。每次调用显式绑定文件，不读取主控或上一次运行的状态。以下为仓库根目录下的命令示例。

```powershell
python -m surface_analyzer --headless --recipe single.json --input sample.csv --output-json single-result.json
python -m surface_analyzer --headless --recipe parallel.json --role base=a.csv --role measure=b.csv --output-json parallel-result.json
python -m surface_analyzer --headless --recipe thickness.json --role stack=total.csv --role base1=a.csv --role base2=b.csv --output-json thickness-result.json
```

只扣一层时不传 base2。含空格的路径用双引号包住整个参数，如 `--role "base1=D:\Lab Data\a.csv"`。命令行分析参数由 Recipe 决定。省略输出路径时 JSON 写到标准输出。调用方仅在退出码 0 时消费本次结果，失败时旧 JSON 可能仍在。退出码 2 为参数错误，10 为输入错误，20 为计算异常，30 为输出失败。

```python
from surface_analyzer.recipe_engine import run_recipe
from surface_analyzer.recipe_library import read_recipe

job = run_recipe(read_recipe("single.json"), {"single": "sample.csv"})
print(job.report["layers"]["single"]["displayed"])
rows = job.records["single"]["source_indices"]
```

- 使用有唯一列名的分隔文本点表，推荐 UTF-8，自动编码按 UTF-8 BOM 兼容读取。其他编码在导出前指定。每行一条记录，按保存的列名和单位读取。关闭自动抽样时处理全部点，内存随点数增长。开启自动抽样且达到文件大小或超过点数限制会停止。
- 姿态后执行手动 ROI，同视图取并集，跨视图取交集。支持矩形、圆、点、线及五种滤波模式。支持固定偏移、自动配准或不配准。取消使用 threading.Event，进度回调接收百分比及阶段名称。取消在各检查点生效。
- JSON 为指标报告。每层 metrics 是原始分析指标，displayed 和 judgment 使用显示面型。坐标和 Mean Z 用 mm，PV、TTV、RMS、3σ 用 µm，角度用 µrad。source_indices 是去除无效值之前的零基数据行索引，跳过表头和空行。点数组及膜厚匹配明细保留在 Python 结果中。
- 此入口只输出 JSON，不执行桌面 CSV、PNG 或导出归零设置。矩阵、仪器格式、公式、手动删除、图像定位、智能抓面、VIG 和三维工作流继续走桌面流程。引擎未替换现有双击入口。
- 改动后先运行 `python -m pytest -q tests/test_recipe_engine.py tests/test_headless_core.py`。测试包含真实主窗口与禁用 Qt 的子进程。

### V5.2.0 试用升级检查

试用期保留 `RELEASE_CHANNEL = "trial"`，正式发布前核对版本与渠道、窗口显示和安装包来源。主程序不再内置试用 VIG。升级时只清理安装目录下的 `trial_modules`，保留用户扩展目录。验收时模拟旧目录残留，确认升级后只从正常模块目录加载 vig-image。仅装过随包试用 VIG 的用户需要另装正式扩展。
