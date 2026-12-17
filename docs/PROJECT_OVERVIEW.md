# 面型与 Rxy 分析工具 · 开发快速接手

桌面程序用 Python、PyQt6 和 Matplotlib 处理扫描测点。操作员在主控统一坐标、单位和有效区域，再将点集送往膜厚、平行度、VIG 像面或通用三维拟合。维护时先定位用户看到的结果来自哪一份点集。

## 第一分钟，确认代码和用户版本

在仓库根目录读 [AGENTS.md](../AGENTS.md)，然后执行以下只读命令。

```sh
git status --short --branch
git log -1 --oneline
python -c "from surface_analyzer.version import APP_VERSION; print(APP_VERSION)"
```

以当前检出文件和构建来源为准。下表是文档核对时的两个基线，分支会继续变化。相同版本号可以有多个试用构建。

| 核对基线 | 可以据此判断的功能 |
|---|---|
| [main 的 60e126a](https://github.com/imbingo/surface-rxy-zxy-analyzer/tree/60e126ae0b9f6823409a6e9ec330a5a75efcb74e) · V5.1.9 | 已内置通用三维拟合，尚无多面形貌模块 |
| [试用 0d29808](https://github.com/imbingo/surface-rxy-zxy-analyzer/tree/0d298086aab193a3884cd6d87dd98d36cc26befb) · V5.2.0 | 包含膜厚缓存、ROI 折叠修复、多面形貌、独立色标、投影和 Zygo 写入修复。合并情况查 [PR #21](https://github.com/imbingo/surface-rxy-zxy-analyzer/pull/21) |

遇到“试用版有、源码找不到”，先查提交和分支。不要凭版本号从旧分支覆盖新实现。试用包的模块装载方式也可能与源码环境不同。

## 接下来三分钟，按问题选入口

| 要解决的问题 | 先读 | 第一项核对 |
|---|---|---|
| 导入、ROI、切文件、卡顿或闪退 | [架构与状态](ARCHITECTURE.md)、[故障记录](KNOWN_ISSUES.md) | 当前文件、点数、坐标变换、缓存命中、最后完成的任务 |
| PV、角度、膜厚或报告数值不一致 | [算法与单位](ALGORITHMS.md) | 两端是否比较了相同点集、基准、单位和残差定义 |
| 界面、图像定位、自动化或新功能 | [模块地图](MODULE_MAP.md)、[设计原则](DESIGN_RULES.md) | 谁持有数据，桌面和 Recipe 分别经过哪里 |
| 试用、发版或 CI 故障 | [维护与发布](MAINTENANCE.md) | 交付授权、触发事件、安装包来源和验收范围 |
| 未来需求和交接 | [路线图](ROADMAP.md) | 区分试用中、候选项和研究验证 |

## 本地启动与小范围验证

仓库根目录，推荐使用独立的 Python 3.12 环境。依赖已安装时跳过第一行。桌面启动需要可用的图形环境。

```sh
python -m pip install -r requirements-dev.txt
python -m surface_analyzer
```

只改导入或投影时按模块地图挑相关用例。例子为工作组与通用拟合。

```sh
python -m pytest -q tests/test_workspace_cache.py tests/test_generic_feature_workspace.py
```

首次复现可用 [三维拟合样例](../demo_data/generic-plane-fit/README.md)。记录从导入策略到最终读数的最短操作序列。先确认单位和有效点，再看拟合与显示。无界面引擎的支持范围见[维护说明](MAINTENANCE.md)。
