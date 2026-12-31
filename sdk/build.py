"""Build from checkout. Exclude this build-only file from the SDK archive."""
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

root = Path(__file__).resolve().parent
with ZipFile('Surface-Plugin-SDK.zip', 'w', ZIP_DEFLATED) as archive:
    for path in root.rglob('*'):
        if path.is_file() and path.name != 'build.py' and path.suffix in {'.py','.pyi','.csv','.json','.md','.txt','.svg','.png'}:
            archive.write(path, path.relative_to(root))
    archive.write(root.parent/'surface_analyzer/plugin_checks.py', 'plugin_checks.py')
