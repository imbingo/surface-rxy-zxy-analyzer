"""Static compatibility checks only. Plugins execute with user privileges."""
import ast
from pathlib import Path

RESERVED = {'single','gap','parallel','generic-plane-fit','thickness','parallelism'}
ALLOWED = set('csv json math pathlib typing collections dataclasses statistics datetime itertools functools io re enum decimal numpy scipy pandas matplotlib PyQt6 openpyxl'.split())


def check_imports(root):
    root = Path(root)
    for path in root.rglob('*.py'):
        if not path.resolve().is_relative_to(root.resolve()):
            raise ValueError('源码路径越界')
        try:
            tree = ast.parse(path.read_bytes().decode('utf-8-sig'), filename=str(path))
        except (SyntaxError, UnicodeError) as exc:
            line = getattr(exc, 'lineno', None) or 1
            raise ValueError(f'{path.name}:{line} 源码语法或 UTF-8 编码错误：{exc}') from exc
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
