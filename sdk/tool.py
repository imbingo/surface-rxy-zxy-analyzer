"""Run with python tool.py COMMAND PLUGIN_DIRECTORY."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import shutil
import sys
import threading
import zipfile

ROOT = Path(__file__).resolve().parent


sys.path.insert(0, str(ROOT))
from plugin_checks import RESERVED, check_imports


def check(path):
    data = json.loads((path/'extension.json').read_text(encoding='utf8'))
    if (path.name in RESERVED or not re.fullmatch('[a-z][a-z0-9_-]{2,63}', path.name) or data['id'] != path.name
            or data['api_version'] != 1 or data['type'] != 'module'
            or data['entrypoint'] != '__init__.py' or not (path/'__init__.py').is_file()):
        raise ValueError('请检查目录、入口与 API v1 清单')
    check_imports(path)


class MockHost:
    app_version = 'MOCK'
    api_version = 1
    data_revision = (0, 0)

    def evaluate_polynomial(self, model, x, y):
        raise NotImplementedError('模拟环境无法计算真实曲面')

    def save_path(self, *args):
        return None

    def make_canvas(self, figure):
        from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
        return FigureCanvasQTAgg(figure)

    capabilities = {'processed_layer_v1', 'polynomial_fit_v1'}
    TaskCancelled = InterruptedError

    def current_layer_snapshot(self):
        import numpy as np
        x, y, z = np.loadtxt(ROOT/'data/xyz.csv', delimiter=',', skiprows=1).T
        return dict(data_revision=self.data_revision, x=x, y=y, z=z, mock=True, sampled=False, name='模拟数据')

    processed_layer_snapshot = current_layer_snapshot

    def fit_polynomial(self, x, y, z, order):
        # Fixed UI fixture, never a numerical solver.
        powers = [(0,0),(1,0),(0,1),(2,0),(1,1),(0,2)]
        return dict(physical_coefficients=dict.fromkeys(powers, .001),
                    coefficients=[.001]*6, powers=powers, residual_rms_um=1/order,
                    sse_mm2=len(z)*1e-6/order**2, point_count=len(z), condition=1,
                    x_center=0, y_center=0, x_scale=1, y_scale=1)

    def settings_value(self, key, default=None):
        return default

    def set_setting(self, *args): pass
    def register_task_controls(self, widgets): pass
    def refresh_module_chrome(self): pass
    def status(self, message): print(message)

    def run_task(self, name, fn, success, on_error=None):
        success(fn(print, threading.Event()))


def main():
    # Windows redirected streams can default to a legacy code page even when
    # the terminal supports Unicode. Configure only the command-line entry.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, 'reconfigure'):
            stream.reconfigure(encoding='utf-8', errors='backslashreplace')
    parser = argparse.ArgumentParser()
    parser.add_argument('cmd', choices=['new','check','pack','debug','smoke'])
    parser.add_argument('path', type=Path)
    parser.add_argument('--force', action='store_true')
    args = parser.parse_args()
    path = args.path.resolve()
    if args.cmd == 'new':
        if path.name in RESERVED or not re.fullmatch('[a-z][a-z0-9_-]{2,63}', path.name):
            parser.error('invalid id')
        shutil.copytree(ROOT/'template/hello-layer', path)
        for name in ('extension.json','__init__.py'):
            file = path/name
            file.write_text(file.read_text(encoding='utf8').replace('hello-layer', path.name), encoding='utf8')
    check(path)
    if args.cmd == 'pack':
        files = {}
        for file in path.rglob('*'):
            if file.is_symlink():
                raise ValueError('禁止链接')
            if file.is_file() and '__pycache__' not in file.parts and file.suffix != '.pyc':
                files[file.relative_to(path).as_posix()] = file.read_bytes()
        files.pop('checksums.json', None)
        files['checksums.json'] = json.dumps({k: hashlib.sha256(v).hexdigest() for k,v in files.items()}).encode()
        with zipfile.ZipFile(path.parent/(path.name+'.zip'), 'w' if args.force else 'x', zipfile.ZIP_DEFLATED) as out:
            for name, body in files.items():
                out.writestr(path.name+'/'+name, body)
    if args.cmd in ('debug','smoke'):
        from PyQt6.QtWidgets import QApplication, QWidget, QHBoxLayout
        app = QApplication([])
        window = QWidget()
        window.setWindowTitle('模拟调试 · 无计量效力')
        line = QHBoxLayout(window)
        spec = importlib.util.spec_from_file_location('demo', path/'__init__.py', submodule_search_locations=[str(path)])
        module = sys.modules['demo'] = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        plugin = module.create_module(MockHost())
        assert not plugin.icon('#606974').isNull()
        line.addWidget(plugin.build_sidebar(QWidget()))
        line.addWidget(plugin.build_panel())
        if args.cmd == 'debug':
            window.show()
            app.exec()
        elif plugin.key == 'quadratic-modes':
            plugin.sn.setText('MOCK')
            plugin.stage.setText('demo')
            plugin.run()
            assert plugin.rows[0]['模式'].startswith('模拟')
    print('OK', path.name)


if __name__ == '__main__':
    main()
