"""Portable, versioned groups of source files and single-layer Recipes."""

import hashlib
import json
import os
import shutil
import tempfile
import zipfile
from dataclasses import dataclass
from pathlib import Path, PureWindowsPath

from .recipe_library import validate_recipe


@dataclass(frozen=True)
class WorkspaceFile:
    path: Path
    recipe: dict | None = None
    fingerprint: tuple[int, int] | None = None
    sha256: str | None = None
    storage: tempfile.TemporaryDirectory | None = None
    reader: dict | None = None
    group: str = ''
    role: str = ''
    result: dict | None = None


def result_details(quality, metadata):
    """Detach JSON-compatible provenance, representing non-finite statistics as null."""
    import math

    def normalize(value):
        if isinstance(value, dict):
            return {str(key): normalize(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [normalize(item) for item in value]
        if isinstance(value, float) and not math.isfinite(value):
            return None
        if hasattr(value, 'tolist'):
            return normalize(value.tolist())
        if isinstance(value, Path):
            return str(value)
        return value

    quality = dict(quality or {})
    quality.setdefault('estimated', False)
    quality.setdefault('sampled', False)
    quality.setdefault('extrema_preserved', True)
    quality.setdefault('label', '抽样估计' if quality['estimated'] else '全量计算')
    quality.setdefault('warning', '输入包含估计值，请核对结果质量。' if quality['estimated'] else '')
    return normalize({'quality': quality, 'metadata': metadata or {}})


def fingerprint(path):
    stat = path.stat()
    return stat.st_size, stat.st_mtime_ns


def _copy_and_hash(source, destination, check_cancel):
    digest = hashlib.sha256()
    while block := source.read(1024 * 1024):
        check_cancel()
        digest.update(block)
        destination.write(block)
    return digest.hexdigest()


def write_group(target, entries, active, *, attachments=(), check_cancel=lambda: None):
    target = Path(target)
    if not entries or not 0 <= active < len(entries):
        raise ValueError('请选择工作组里的当前文件。')
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as handle:
            temporary = Path(handle.name)
        with zipfile.ZipFile(temporary, 'w', zipfile.ZIP_DEFLATED, compresslevel=3) as archive:
            rows = []
            for index, entry in enumerate(entries):
                check_cancel()
                source = entry.path
                before = fingerprint(source)
                if entry.fingerprint is not None and before != entry.fingerprint:
                    raise ValueError(f'源文件已变化，请重新打开后导出。{source.name}')
                member = f'data/{index}/{source.name}'
                with source.open('rb') as stream, archive.open(member, 'w', force_zip64=True) as out:
                    digest = _copy_and_hash(stream, out, check_cancel)
                if before != fingerprint(source) or (entry.sha256 and entry.sha256 != digest):
                    raise ValueError(f'源文件内容已变化。{source.name}')
                row = dict(name=source.name, sha256=digest, recipe=entry.recipe, reader=entry.reader)
                if entry.group:
                    row.update(group=entry.group, role=entry.role)
                if entry.result is not None:
                    row['result'] = entry.result
                rows.append(row)
            manifest = dict(format='SurfaceAnalyzerFileWorkspace', version=1, active=active, files=rows)
            archive.writestr('workspace.json', json.dumps(manifest, ensure_ascii=False, allow_nan=False))
            for name, path in attachments:
                check_cancel()
                archive.write(path, name)
        check_cancel()
        os.replace(temporary, target)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def read_group(source, supported_suffixes, *, check_cancel=lambda: None):
    storage = tempfile.TemporaryDirectory(prefix='surface-workspace-')
    root = Path(storage.name).resolve()
    try:
        with zipfile.ZipFile(source) as archive:
            names = archive.namelist()
            if len(names) != len(set(names)):
                raise ValueError('工作组包含重名附件。')
            if archive.getinfo('workspace.json').file_size > 64 * 1024 * 1024:
                raise ValueError('工作组清单过大。')
            manifest = json.loads(archive.read('workspace.json'))
            if (not isinstance(manifest, dict)
                    or manifest.get('format') != 'SurfaceAnalyzerFileWorkspace'
                    or manifest.get('version') != 1):
                raise ValueError('工作组格式或版本不受支持。')
            rows, active = manifest.get('files'), manifest.get('active')
            if not isinstance(rows, list) or type(active) is not int or not 0 <= active < len(rows):
                raise ValueError('工作组文件清单或当前项无效。')
            entries = []
            size = 0
            for index, row in enumerate(rows):
                check_cancel()
                if not isinstance(row, dict):
                    raise ValueError('工作组文件条目无效。')
                name = row.get('name')
                if (not isinstance(name, str) or not name or name in ('.', '..')
                        or name != Path(name).name or name != PureWindowsPath(name).name
                        or PureWindowsPath(name).is_reserved() or any(c in name for c in ':*?"<>|\\')
                        or Path(name).suffix.casefold() not in supported_suffixes):
                    raise ValueError('工作组包含无效或暂不支持的源文件名。')
                recipe = row.get('recipe')
                if recipe is not None:
                    validate_recipe(recipe)
                    if recipe.get('recipe_type') == 'SurfaceAnalyzerCompositeRecipe':
                        raise ValueError('文件状态应使用单层 Recipe。')
                reader = row.get('reader')
                if reader is not None:
                    validate_recipe(reader)
                    if not set(reader) <= {'input', 'large_file', 'units'}:
                        raise ValueError('工作组导入参数格式无效。')
                if any(not isinstance(row.get(key, ''), str) for key in ('group', 'role')):
                    raise ValueError('工作组分组标签无效。')
                details = row.get('result')
                if details is not None and (reader is None or not isinstance(details, dict) or
                        any(not isinstance(details.get(key), dict) for key in ('quality', 'metadata'))):
                    raise ValueError('工作组计算结果追溯格式无效。')
                member = f'data/{index}/{name}'
                size += archive.getinfo(member).file_size
                entries.append((member, row, recipe))
            if size > shutil.disk_usage(root).free:
                raise ValueError('解包所需空间超过当前可用磁盘空间。')
            result = []
            for member, row, recipe in entries:
                check_cancel()
                path = root / member
                path.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(member) as stream, path.open('xb') as out:
                    digest = _copy_and_hash(stream, out, check_cancel)
                if digest != row.get('sha256'):
                    raise ValueError(f"源文件校验失败。{row['name']}")
                result.append(WorkspaceFile(path, recipe, fingerprint(path), digest, storage,
                                            row.get('reader'), row.get('group', ''), row.get('role', ''),
                                            result_details(row['result']['quality'], row['result']['metadata'])
                                            if row.get('result') is not None else None))
            return result, active
    except (KeyError, zipfile.BadZipFile) as exc:
        storage.cleanup()
        raise ValueError('工作组 ZIP 无效或缺少源文件。') from exc
    except BaseException:
        storage.cleanup()
        raise
