"""Static compatibility checks only. Plugins execute with user privileges."""
import ast
from pathlib import Path

ALLOWED = set('csv json math pathlib typing collections dataclasses statistics datetime itertools functools io re enum decimal numpy scipy pandas matplotlib PyQt6 openpyxl'.split())


def check_imports(root):
    root = Path(root)
    for path in root.rglob('*.py'):
        if not path.resolve().is_relative_to(root.resolve()):
            raise ValueError('源码路径越界')
        tree = ast.parse(path.read_bytes(), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                if node.level:
                    if node.level > len(path.relative_to(root).parts):
                        raise ValueError('相对导入越界')
                    continue
                names = [node.module]
            else:
                continue
            for name in names:
                if name.split('.')[0] not in ALLOWED | {'__future__'}:
                    raise ValueError(f'{path.name}:{node.lineno} 未开放依赖 {name}')
