# 中文开发指南
命令行工具会将标准输出和错误输出设为 UTF-8，支持 Windows 下重定向中文进度日志。
解压后在此目录打开终端。使用独立 Python 环境，安装 PyQt6 numpy openpyxl。

    python tool.py new my-layer
    python tool.py debug my-layer
    python tool.py check my-layer
    python tool.py smoke examples/quadratic-modes
    python tool.py pack my-layer

编辑 my-layer/__init__.py 与 extension.json。目录名、id 和模块 key 保持一致，修改名称、作者、描述、版本和依赖。以小写字母开头，3 至 64 位，可用小写字母、数字、短横和下划线。type 为 module，api_version 为 1，最低版本 minimum_app_version，所需能力 required_capabilities 也须在工厂核对。相对导入限包内。打包输出同级 ZIP，拒绝覆盖，摘要只校验完整性。
本阶段先手动把包目录放到 %LOCALAPPDATA%/SurfaceRxyZxyAnalyzer/module_extensions/ 下，重启匹配宿主。旧同版本宿主可能不提供能力。用宿主 --check-module-extension 目录 --output-json check.json 查看诊断。开发机安装的包不会进入 EXE。

第三轮预览支持 pack --force 覆盖。多文件请使用相对导入，保留内置 ID 不可使用。声明 lazy_load 为 true 时应保留包内图标、分类和关键词。安装 matplotlib 后可调用模拟画布。MockHost.evaluate_polynomial 会明确拒绝数值计算。
匹配宿主可用 --dev-plugin 目录 --output-json 诊断.json 加载可信开发模块，工厂会在检查和实际加载时分别运行，不要在工厂写文件。--safe-mode 本次跳过外部模块和格式发现。--check-format-extension 目录 --output-json 诊断.json 只做格式清单和静态导入检查，不能验证实际读取。

## 支持 ZIP 管理的宿主
在「全部模块 → ＋ 安装插件」或「其他 → 扩展管理 → 安装 / 更新 ZIP」选择工具生成的原始压缩包。核对 ID、版本和可信来源后确认。关闭所有实例并重新启动。仅添加了这项功能的宿主支持上述操作，旧版请按前文手动安装。手动安装与 ZIP 管理不要混用。
同 ID 更新必须提高版本。启用后首次打开插件验证成功才释放备份。初始化失败后请重启以重新加载旧版。卸载由扩展管理发起，重启生效，保留用户设置。摘要文件只能发现文件不一致，不能确认发布者身份。
