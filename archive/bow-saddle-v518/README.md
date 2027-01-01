# 面型模态分析 1.0.0（Surface V5.1.8 存档）

当前版本请优先使用 [二阶模态 SDK 示例](../../sdk/examples/quadratic-modes)。此处保留旧版插件源码和安装脚本，供 V5.1.8 用户复现历史结果。旧版直接依赖宿主的 surface_analyzer.polynomial，不建议与新版同时安装。

保留本目录结构，关闭主程序后运行 install.cmd。详见 [安装与系数说明](README.txt)。发布包不自动包含此存档。

新版 V5.2.0.2 禁止插件直接导入该内部模块。本存档清单限定为 V5.1.8。在 V5.1.8 源码根目录运行以下命令验证扩展加载及已知曲面的 Bow、马鞍分量和主轴角。

```sh
python -m surface_analyzer --check-module-extension /path/to/bow-saddle
```
