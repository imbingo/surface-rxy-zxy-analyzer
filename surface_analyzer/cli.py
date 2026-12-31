"""Command-line entry point for GUI startup and headless integration."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .version import APP_VERSION, SOURCE_BASE_VERSION, SOURCE_COMMIT


EXIT_OK = 0
EXIT_ARGUMENT = 2
EXIT_INPUT = 10
EXIT_ANALYSIS = 20
EXIT_OUTPUT = 30


def _column(value: str) -> int | str:
    try:
        return int(value)
    except ValueError:
        return value


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="surface-analyzer", description=f"面型及Rxy分析工具 {APP_VERSION}")
    parser.add_argument("--composite-worker", help=argparse.SUPPRESS)
    parser.add_argument("--check-image-location",action="store_true",help="隔离验证光学区域识别、双 Mark 建系与 Recipe")
    parser.add_argument("--check-v519", action="store_true", help="隔离验证 V5.1.9 内置模块、DATX 和光学读取")
    parser.add_argument("--check-optical", action="store_true", help="隔离设置验证图像关联与内置 PLUX/ASC 后退出")
    parser.add_argument("--check", action="store_true", help="检查依赖和模块导入后退出")
    parser.add_argument("--check-v507", "--check-v508", dest="check_v507", action="store_true", help="隔离设置验证当前版本页面、报告和可选 VIG 子进程后退出")
    parser.add_argument("--vig-extension", metavar="DIR", help="V5.0.7 自检使用的 VIG 扩展目录；不指定时验证未安装情形")
    parser.add_argument("--check-adjustment", action="store_true", help="隔离设置运行装调页面自检后退出")
    parser.add_argument("--check-composite", action="store_true", help="隔离设置验证组合任务、子进程与取消后退出")
    parser.add_argument("--check-workspace", action="store_true", help="隔离设置验证派生列、ROI 色标和报告后退出")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--safe-mode', action='store_true', help='本次跳过外部模块与格式扩展')
    modes.add_argument('--dev-plugin', metavar='DIR', help='加载可信开发模块目录')
    modes.add_argument('--check-format-extension', metavar='DIR', help='静态检查格式扩展')
    modes.add_argument("--check-module-extension", metavar="DIR",
                        help="验证并自检可选模块扩展后退出")
    parser.add_argument("--input", help="启动 GUI 后自动载入文件，或作为无界面分析输入")
    parser.add_argument("--recipe", help="无界面执行已导出的单层、膜厚或平行度 Recipe")
    parser.add_argument("--role", action="append", default=[], metavar="ROLE=PATH",
                        help="组合 Recipe 的文件角色，可重复指定")
    parser.add_argument("--headless", action="store_true", help="不打开 GUI，输出 JSON 结果")
    parser.add_argument("--output-json", help="无界面分析 JSON 输出路径；省略时写到标准输出")
    parser.add_argument("--x-column", type=_column, default=0, help="X 列名或 0 基列索引")
    parser.add_argument("--y-column", type=_column, default=1, help="Y 列名或 0 基列索引")
    parser.add_argument("--z-column", type=_column, default=2, help="Z 列名或 0 基列索引")
    parser.add_argument("--x-unit", default="mm", choices=("mm", "um", "µm", "nm"))
    parser.add_argument("--y-unit", default="mm", choices=("mm", "um", "µm", "nm"))
    parser.add_argument("--z-unit", default="mm", choices=("mm", "um", "µm", "nm"))
    parser.add_argument("--filter", dest="filter_mode", default="off",
                        choices=("off", "mad", "local_median", "sigma_clip", "gaussian_lowpass"))
    parser.add_argument("--neighbor-k", type=int, default=12)
    parser.add_argument("--threshold-um", type=float, default=5.0)
    parser.add_argument("--sigma-k", type=float, default=3.0)
    parser.add_argument("--sigma-iterations", type=int, default=5)
    parser.add_argument("--sigma-residual-order", default="order1",
                        choices=("order1", "order2", "order3", "follow_detrend"))
    parser.add_argument("--gaussian-sigma-mm", type=float, default=0.05)
    parser.add_argument("--max-points", type=int, default=100_000)
    def pose_argument(value):
        from .pose_operations import valid_action
        if not valid_action(value):
            raise argparse.ArgumentTypeError('未知姿态变换；Rz格式为 RZ(角度,中心X,中心Y)')
        return value
    parser.add_argument("--transform", action="append", default=[], type=pose_argument,
                        help="姿态操作，含 RZ(角度,中心X,中心Y)，坐标单位mm")
    parser.add_argument("--vig-run", action="store_true", help="无界面单次集中运行 VIG 自动化批算")
    parser.add_argument("--vig-root", help="VIG 自动化监控根目录")
    parser.add_argument("--vig-code", action="append", default=[], help="要计算的物料编码（可重复或逗号分隔）")
    parser.add_argument("--vig-mid-um", type=float, default=None, help="VIG mid 固定厚度 (µm)")
    parser.add_argument("--vig-low-um", type=float, default=None, help="VIG low 固定厚度 (µm)")
    parser.add_argument("--vig-tol-mm", type=float, default=0.01, help="VIG XY 匹配容差 (mm)")
    parser.add_argument("--vig-gap-tolerance-um", type=float, default=500.0, help="膜厚直接相减 XY 容差 (µm)")
    parser.add_argument("--vig-zero-xy", action="store_true", help="各层有效扫描点集 XY 中心归零")
    parser.add_argument("--vig-candidate-policy", default="latest", choices=("ask", "latest", "retest"),
                        help="多候选文件消歧策略")
    return parser


def _run_check_module_extension(extension_dir: str, output_json: str | None) -> int:
    from .module_extensions import (
        API_VERSION, ModuleHost, ModuleExtensionRegistry, validate_module_object,
    )

    extension_path = Path(extension_dir).expanduser().resolve()
    registry = ModuleExtensionRegistry(
        root=extension_path.parent, app_version=APP_VERSION)
    payload = {'ok': False, 'path': str(extension_path), 'api_version': API_VERSION}
    try:
        entries = registry.entries()
        entry = next((item for item in entries
                      if item['path'].resolve() == extension_path), None)
        if entry is None:
            raise ValueError("目录中没有有效的 extension.json")
        payload.update({
            'id': entry.get('id'),
            'name': entry.get('name'),
            'version': entry.get('version'),
            'manifest_status': entry.get('status'),
        })
        if entry.get('status') != 'ready':
            raise ValueError(entry.get('status', '扩展清单无效'))
        if entry['id'] not in ('vig-image', 'generic-plane-fit'):
            from .plugin_checks import check_imports
            check_imports(extension_path)
        host = ModuleHost(None, entry['id'])
        module = registry.load(entry, host)
        if module is None:
            raise ValueError(entry.get('status', '扩展加载失败'))
        validate_module_object(module, entry)
        package = entry.get('_package')
        self_check = getattr(package, 'self_check', None)
        check_result = self_check() if callable(self_check) else {'ok': True}
        if check_result is None:
            check_result = {'ok': True}
        if not isinstance(check_result, dict):
            check_result = {'ok': bool(check_result), 'result': check_result}
        payload['self_check'] = check_result
        payload['ok'] = bool(check_result.get('ok', True))
        if not payload['ok']:
            raise ValueError(check_result.get('error', '扩展 self_check 未通过'))
    except Exception as exc:
        payload['ok'] = False
        payload['error'] = str(exc)
    payload['app_version'] = APP_VERSION

    text = json.dumps(payload, ensure_ascii=True, indent=2)
    if output_json:
        try:
            output = Path(output_json).expanduser().resolve()
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(text + "\n", encoding="utf-8")
        except OSError as exc:
            print(f"[error] 模块扩展 JSON 写入失败: {exc}", file=sys.stderr)
            return EXIT_OUTPUT
        print(f"[ok] JSON: {output}")
    else:
        print(text)
    if not payload['ok']:
        print(f"[error] 模块扩展检查失败: {payload.get('error', 'invalid results')}",
              file=sys.stderr)
        return EXIT_ANALYSIS
    return EXIT_OK


def _run_recipe(args):
    from .recipe_engine import run_recipe
    from .recipe_library import atomic_json, read_recipe

    try:
        files = {'single': args.input} if args.input else {}
        for pair in args.role:
            role, _, path = pair.partition('=')
            if not role or not path or role in files:
                raise ValueError('文件角色格式错误或重复')
            files[role] = path
        if args.output_json and Path(args.output_json).resolve() in {
                Path(p).resolve() for p in [args.recipe, *files.values()]}:
            raise ValueError('报告路径不能覆盖 Recipe 或数据源')
        result = run_recipe(read_recipe(args.recipe), files)
        payload = json.dumps(result.report, ensure_ascii=False, allow_nan=False, indent=2)
    except (ValueError, KeyError, OSError, TypeError) as exc:
        print(f'[error] {exc}', file=sys.stderr)
        return EXIT_INPUT
    except Exception as exc:
        print(f'[error] Recipe 计算失败 {exc}', file=sys.stderr)
        return EXIT_ANALYSIS
    if args.output_json:
        try:
            atomic_json(args.output_json, result.report)
        except OSError as exc:
            print(f'[error] {exc}', file=sys.stderr)
            return EXIT_OUTPUT
    else:
        print(payload)
    return EXIT_OK


def _run_headless(args: argparse.Namespace) -> int:
    from .api import AnalysisOptions, analyze_file

    if not args.input:
        print("[error] --headless 需要 --input", file=sys.stderr)
        return EXIT_ARGUMENT
    options = AnalysisOptions(
        x_unit=args.x_unit,
        y_unit=args.y_unit,
        z_unit=args.z_unit,
        transform_pipeline=tuple(args.transform),
        filter_mode=args.filter_mode,
        neighbor_k=args.neighbor_k,
        threshold_um=args.threshold_um,
        sigma_k=args.sigma_k,
        sigma_iterations=args.sigma_iterations,
        sigma_residual_order=args.sigma_residual_order,
        gaussian_sigma_mm=args.gaussian_sigma_mm,
    )
    try:
        result = analyze_file(
            args.input,
            options=options,
            x_column=args.x_column,
            y_column=args.y_column,
            z_column=args.z_column,
            max_points=args.max_points,
        )
    except (FileNotFoundError, ValueError, UnicodeError, OSError) as exc:
        print(f"[error] {exc}", file=sys.stderr)
        return EXIT_INPUT
    except Exception as exc:
        print(f"[error] 分析失败: {exc}", file=sys.stderr)
        return EXIT_ANALYSIS

    payload = json.dumps(result.to_dict(), ensure_ascii=False, indent=2)
    if not args.output_json:
        print(payload)
        return EXIT_OK
    try:
        output = Path(args.output_json).expanduser().resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(payload + "\n", encoding="utf-8")
    except OSError as exc:
        print(f"[error] JSON 写入失败: {exc}", file=sys.stderr)
        return EXIT_OUTPUT
    print(f"[ok] JSON: {output}")
    return EXIT_OK


def _run_gui(input_path: str | None) -> int:
    from PyQt6.QtCore import Qt, QTimer
    from PyQt6.QtGui import QColor, QFont, QIcon, QPainter, QPixmap
    from PyQt6.QtWidgets import QApplication, QMessageBox, QSplashScreen

    app = QApplication(sys.argv)
    from .plugin_install import startup
    startup()
    resource_root = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parents[1]))
    icon_path = resource_root / "assets" / "SurfaceRxyZxyAnalyzer.png"
    icon = QIcon(str(icon_path)) if icon_path.exists() else QIcon()
    if not icon.isNull():
        app.setWindowIcon(icon)

    splash_pixmap = QPixmap(560, 330)
    splash_pixmap.fill(QColor("#f7f9fb"))
    painter = QPainter(splash_pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    if icon_path.exists():
        logo = QPixmap(str(icon_path)).scaled(
            196, 196, Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation)
        painter.drawPixmap((560 - logo.width()) // 2, 28, logo)
    painter.setPen(QColor("#263746"))
    painter.setFont(QFont("Microsoft YaHei UI", 15, QFont.Weight.DemiBold))
    painter.drawText(0, 230, 560, 32, Qt.AlignmentFlag.AlignCenter, "面型及 Rxy 分析工具")
    painter.setPen(QColor("#657786"))
    painter.setFont(QFont("Microsoft YaHei UI", 9))
    painter.drawText(0, 264, 560, 24, Qt.AlignmentFlag.AlignCenter, APP_VERSION)
    painter.end()

    splash = QSplashScreen(splash_pixmap)
    splash.setWindowFlag(Qt.WindowType.WindowStaysOnTopHint, True)
    splash.show()

    def stage(message: str) -> None:
        splash.showMessage(
            message, Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignBottom,
            QColor("#526575"))
        splash.repaint()

    from .startup_trace import StartupTrace
    startup = StartupTrace(stage)
    try:
        startup.mark("正在加载分析模块...")
        from .app import SurfaceAnalyzerPro

        startup.mark("正在初始化绘图与分析工作区...")
        window = SurfaceAnalyzerPro(startup_progress=startup.mark)
        startup.mark("正在恢复导入策略与界面设置...")
        startup.mark('显示主窗口与首帧绘图')
        window.show()
        if input_path:
            QTimer.singleShot(0, lambda: window.open_workspace_file(input_path))
        splash.finish(window)
        window.statusBar().showMessage(f"{APP_VERSION} 已就绪", 4000)
        QTimer.singleShot(500, startup.close)
        try:
            return app.exec()
        finally:
            startup.close()
    except Exception as exc:
        startup.close(error=exc)
        splash.close()
        from .startup_trace import default_log_dir
        log_dir = default_log_dir()
        try:
            log_dir.mkdir(parents=True, exist_ok=True)
            (log_dir / "startup_error.log").write_text(
                f"{APP_VERSION}\n{type(exc).__name__}: {exc}\n", encoding="utf-8")
        except OSError:
            pass
        QMessageBox.critical(None, "启动失败", f"软件启动失败：\n{exc}\n\n错误日志：{log_dir}")
        return EXIT_ANALYSIS


def _run_vig_batch(args: argparse.Namespace) -> int:
    from .vig_automation import material_folder, parse_material_codes, run_material_once

    if not args.vig_root or not Path(args.vig_root).is_dir():
        print("[error] --vig-run 需要指定有效的 --vig-root 目录", file=sys.stderr)
        return EXIT_INPUT
    codes = parse_material_codes(",".join(args.vig_code or []))
    if not codes:
        print("[error] --vig-run 需要至少一个 --vig-code 物料编码", file=sys.stderr)
        return EXIT_ARGUMENT
    vig_config = None
    if args.vig_mid_um is not None and args.vig_low_um is not None:
        vig_config = {
            "electrodes": {
                "up": {"mode": "file"},
                "mid": {"mode": "fixed", "value_um": float(args.vig_mid_um)},
                "low": {"mode": "fixed", "value_um": float(args.vig_low_um)},
            },
            "calculation": {"tolerance_mm": float(args.vig_tol_mm)},
        }
    reader = {
        "input": {},
        "units": {"x_unit": args.x_unit, "y_unit": args.y_unit, "z_unit": args.z_unit},
        "large_file": {"auto_sample": False, "mode": "full"},
    }
    results = []
    root = Path(args.vig_root).expanduser().resolve()
    for code in codes:
        folder = material_folder(root, code)
        res = run_material_once(
            folder,
            reader=reader,
            vig_config=vig_config,
            gap_tolerance_mm=float(args.vig_gap_tolerance_um) / 1000.0,
            zero_xy=bool(args.vig_zero_xy),
            candidate_policy=args.vig_candidate_policy,
        )
        results.append(res)
    payload = {"ok": all(r["status"] == "ok" for r in results), "results": results}
    text = json.dumps(payload, ensure_ascii=False, indent=2)
    if args.output_json:
        out = Path(args.output_json).expanduser().resolve()
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text + "\n", encoding="utf-8")
    else:
        print(text)
    return EXIT_OK if payload["ok"] else EXIT_ANALYSIS


def main(argv: list[str] | None = None) -> int:
    from .runtime_profile import activate
    args = build_parser().parse_args(argv)
    if args.recipe or args.role:
        if not args.headless or not args.recipe:
            print('[error] 需要同时指定 --headless --recipe', file=sys.stderr)
            return EXIT_ARGUMENT
        return _run_recipe(args)
    if args.check_format_extension:
        from .format_extensions import FormatRegistry
        from .plugin_checks import check_imports
        path = Path(args.check_format_extension).resolve()
        try:
            entry = next((e for e in FormatRegistry(path.parent).entries()
                          if e['path'].resolve() == path), None)
            if not entry or entry['status'] != 'ready':
                raise ValueError(entry['status'] if entry else '未找到格式扩展清单')
            check_imports(path)
            payload = dict(ok=True, id=entry['id'], static_only=True)
        except Exception as exc:
            payload = dict(ok=False, error=str(exc))
        text = json.dumps(payload, ensure_ascii=False)
        if args.output_json:
            output = Path(args.output_json)
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(text, encoding='utf8')
        else:
            print(text)
        return EXIT_OK if payload['ok'] else EXIT_ANALYSIS
    if args.safe_mode:
        import os
        os.environ['SURFACE_SAFE_MODE'] = '1'
    activate()
    if args.composite_worker:
        from .composite_runner import child_main
        return child_main(args.composite_worker)
    if args.vig_run:
        return _run_vig_batch(args)
    if args.check_v507:
        from .v507_smoke import run
        return run(args.vig_extension, args.output_json)
    if args.check_composite:
        from .composite_smoke import run
        return run(args.output_json)
    if args.check_image_location:
        from .image_location_smoke import run
        return run(args.output_json)
    if args.check_v519:
        from .v519_smoke import run
        return run(args.output_json)
    if args.check_optical:
        from .optical_smoke import run
        return run(args.output_json)
    if args.check_workspace:
        from .workspace_smoke import run
        return run(args.output_json)
    if args.check_module_extension:
        return _run_check_module_extension(
            args.check_module_extension, args.output_json)
    if args.check_adjustment:
        from .adjustment_smoke import run
        return run(args.output_json)
    if args.check:
        from .app import SurfaceAnalyzerPro  # noqa: F401 - import is the dependency check
        print(f"[ok] {APP_VERSION} modules imported")
        print(f"[ok] source base {SOURCE_BASE_VERSION} ({SOURCE_COMMIT})")
        return EXIT_OK
    if args.headless:
        return _run_headless(args)
    import os
    if args.dev_plugin:
        result = _run_check_module_extension(args.dev_plugin, args.output_json)
        if result:
            return result
        os.environ['SURFACE_DEV_MODULE'] = str(Path(args.dev_plugin).resolve())
    return _run_gui(args.input)
