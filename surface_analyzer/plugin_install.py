"""Trusted ZIP lifecycle. Only the GUI startup switches installed directories."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import stat
from tempfile import TemporaryDirectory
from uuid import uuid4
import zipfile

from .format_extensions import BUILTIN_INSTRUMENT_SUFFIXES, FormatRegistry, _version
from .module_extensions import ModuleExtensionRegistry
from .plugin_checks import ALLOWED, RESERVED, check_imports

ROOTS = {'module': ModuleExtensionRegistry, 'format': FormatRegistry}
LIMIT = 32 * 1024 * 1024


def transaction(path):
    return path.parent.parent / '.transactions' / path.parent.name / path.name


def queued(tx):
    return tx.parent/'.queue'/tx.name


def managed(path):
    return (path/'.surface-zip').is_file() and not path.is_symlink()


def unpack(archive, folder):
    with zipfile.ZipFile(archive) as package:
        entries = package.infolist()
        if not 1 <= len(entries) <= 512 or sum(i.file_size for i in entries) > LIMIT:
            raise ValueError('插件包超出 512 项或 32 MiB 限制')
        total = 0
        seen = set()
        for item in entries:
            name = item.filename.rstrip('/')
            parts = name.split('/')
            if (not name or len(name)>220 or name.casefold() in seen
                    or item.flag_bits & 1 or item.file_size > 200*max(item.compress_size,1)
                    or stat.S_ISLNK(item.external_attr >> 16)
                    or any(not part or part.endswith(('.', ' ')) or
                           re.search(r'[\\:*?"<>|\x00-\x1f]', part) or
                           re.fullmatch(r'con|prn|aux|nul|com[0-9]|lpt[0-9]', part.split('.')[0], re.I)
                           for part in parts)):
                raise ValueError('ZIP 路径、链接、重名或压缩率异常')
            seen.add(name.casefold())
            if item.is_dir():
                continue
            dest = folder/name
            dest.parent.mkdir(parents=True, exist_ok=True)
            size = 0
            with package.open(item) as src, dest.open('xb') as dst:
                while chunk := src.read(65536):
                    total += len(chunk)
                    size += len(chunk)
                    if total > LIMIT or size > 200 * max(1, item.compress_size):
                        raise ValueError('ZIP 实际解压大小或压缩率超限')
                    dst.write(chunk)
            if size != item.file_size:
                raise ValueError('ZIP 文件长度不一致')
    roots = list(folder.iterdir())
    if len(roots) != 1 or not roots[0].is_dir():
        raise ValueError('ZIP 必须只含一个插件目录')
    return roots[0]


def read_metadata(path):
    try:
        data = json.loads(path.read_text('utf8'))
        if not isinstance(data, dict):
            raise ValueError()
        return data
    except (OSError, ValueError) as exc:
        raise ValueError(f'{path.name} 缺失或 JSON 格式错误') from exc


def verify(path):
    manifest = read_metadata(path/'extension.json')
    sums = read_metadata(path/'checksums.json')
    actual = {f.relative_to(path).as_posix(): hashlib.sha256(f.read_bytes()).hexdigest()
              for f in path.rglob('*') if f.is_file() and f != path/'checksums.json'}
    if actual != sums or any(k.lower() in ('disabled','.surface-zip') for k in actual):
        raise ValueError('插件文件摘要不一致或包含保留文件')
    key = path.name
    kind = manifest['type']
    if key in RESERVED or key in ('vig-image','sensofar-plux') or kind not in ROOTS:
        raise ValueError('保留 ID 或未知类型')
    entry, = ROOTS[kind](path.parent).entries()
    if entry['status'] != 'ready':
        raise ValueError(entry['status'])
    if not isinstance(manifest.get('name'), str) or not manifest['name'].strip():
        raise ValueError('缺少插件名称')
    deps = manifest.get('dependencies', [])
    if not isinstance(deps,list) or any(d not in ALLOWED or not importlib.util.find_spec(d) for d in deps):
        raise ValueError(f'依赖未开放或缺失 {deps}')
    check_imports(path)
    if kind == 'format':
        taken = set(BUILTIN_INSTRUMENT_SUFFIXES)
        for other in FormatRegistry().entries():
            if other['id'] != key:
                taken.update(other.get('suffixes', []))
        if taken.intersection(entry['suffixes']):
            raise ValueError('格式后缀已被占用')
    return entry


def stage(archive, confirm):
    profile = ModuleExtensionRegistry().root.parent
    profile.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=profile) as tmp:
        payload = unpack(archive, Path(tmp))
        info = verify(payload)
        target = ROOTS[info['type']]().root/payload.name
        if target.exists():
            if not managed(target):
                raise ValueError('请通过原安装渠道管理此扩展')
            old = json.loads((target/'extension.json').read_text('utf8'))
            if _version(info['version']) <= _version(old['version']):
                raise ValueError('同版或降级安装已阻止')
        if not confirm(info, target.exists()):
            return None
        tx = transaction(target)
        if queued(tx).exists():
            raise ValueError('已有更新待重启')
        if tx.exists():
            if not (tx/'.trial').exists() or (tx/'.remove').exists() or (tx/'.failed').exists():
                raise ValueError('已有操作待重启')
            tx = queued(tx)
        tx.parent.mkdir(parents=True, exist_ok=True)
        job = Path(tmp)/'.job'
        job.mkdir()
        (job/'.digest').write_text(hashlib.sha256((payload/'checksums.json').read_bytes()).hexdigest())
        payload.rename(job/payload.name)
        job.rename(tx)
        return target


def uninstall(target):
    if not managed(target):
        raise ValueError('仅可卸载 ZIP 管理的插件')
    tx = transaction(target)
    tx.parent.mkdir(parents=True, exist_ok=True)
    if queued(tx).exists():
        raise ValueError('已有更新待重启')
    if (tx/'.trial').exists() and not (tx/'.failed').exists():
        (tx/'.remove').touch()
        return
    if tx.exists():
        raise ValueError('请先完成上一次操作')
    with TemporaryDirectory(dir=tx.parent) as tmp:
        job = Path(tmp)/'job'
        job.mkdir()
        (job/'.remove').touch()
        job.rename(tx)


def finish(target, success):
    tx = transaction(target)
    if (tx/'.remove').exists() or not (tx/'.trial').exists():
        return
    if not success:
        if target.exists() and not (tx/'.failed').exists():
            target.rename(tx/'.failed')
        if (tx/'.previous').exists():
            (tx/'.previous').rename(target)
    (tx/'.trial').rename(tx/'.done')
    shutil.rmtree(tx)


def switch(root, tx):
    target = root/tx.name
    backup = tx/'.previous'
    payload = tx/tx.name
    if (tx/'.done').exists():
        shutil.rmtree(tx)
        return
    if (tx/'.remove').exists():
        if target.exists():
            if not managed(target):
                raise ValueError('无法卸载非 ZIP 插件')
            target.rename(tx/'.removed')
        shutil.rmtree(tx)
        return
    if (tx/'.trial').exists():
        if (tx/'.failed').exists():
            finish(target, False)
        return
    if payload.exists():
        if (tx/'.digest').read_text() != hashlib.sha256((payload/'checksums.json').read_bytes()).hexdigest():
            raise ValueError('暂存摘要已变更')
        for flag in ('.surface-zip', 'disabled'):
            (payload/flag).unlink(missing_ok=True)
        info = verify(payload)
        if ROOTS[info['type']]().root != root:
            raise ValueError('类型冲突')
        (payload/'.surface-zip').touch()
        if (tx/'.disabled').exists():
            (payload/'disabled').touch()
        if target.exists():
            if not managed(target):
                raise ValueError('不能替换非 ZIP 插件')
            if (target/'disabled').exists():
                (payload/'disabled').touch()
            target.rename(backup)
        payload.rename(target)
    if managed(target):
        (tx/'.trial').touch()
    else:
        raise ValueError('缺少候选版本')


def apply_changes():
    errors = []
    for factory in ROOTS.values():
        root = factory().root
        jobs = transaction(root/'placeholder').parent
        if not jobs.exists():
            continue
        root.mkdir(parents=True, exist_ok=True)
        # Resolve an untested version back to the known-good baseline before
        # promoting a newer queued package. Never make the untested one backup.
        for job in (jobs/'.queue').glob('*'):
            if not job.is_dir() or job.is_symlink() or not re.fullmatch('[a-z][a-z0-9_-]{2,63}', job.name):
                continue
            tx = jobs/job.name
            target = root/job.name
            try:
                payload = job/job.name
                if (job/'.digest').read_text() != hashlib.sha256((payload/'checksums.json').read_bytes()).hexdigest():
                    raise ValueError('排队更新摘要已变更')
                if ROOTS[verify(payload)['type']]().root != root:
                    raise ValueError('插件类型冲突')
            except Exception as exc:
                job.rename(jobs/('.rejected-'+uuid4().hex))
                errors.append(f'{job.name} · {exc}')
                continue
            try:
                if (tx/'.trial').exists():
                    if (target/'disabled').exists():
                        (job/'.disabled').touch()
                    finish(target, False)
                if not tx.exists():
                    job.rename(tx)
            except OSError as exc:
                errors.append(f'{job.name} · {exc}')
        for tx in jobs.iterdir():
            if not tx.is_dir() or tx.is_symlink() or not re.fullmatch('[a-z][a-z0-9_-]{2,63}', tx.name):
                continue
            try:
                switch(root, tx)
            except Exception as exc:
                if not (tx/'.remove').exists() and (tx/'.previous').exists() and not (root/tx.name).exists():
                    (tx/'.previous').rename(root/tx.name)
                if not (tx/'.previous').exists() and (tx/tx.name).is_dir():
                    tx.rename(jobs/('.rejected-'+uuid4().hex))
                errors.append(f'{tx.name} · {exc}')
    return errors


def startup():
    from PyQt6.QtWidgets import QMessageBox
    if os.getenv('SURFACE_SAFE_MODE') == '1':
        return
    marker = ModuleExtensionRegistry().root.parent/'.loading-plugin'
    if marker.exists():
        if QMessageBox.question(None, '恢复启动', '上次加载插件时异常退出。回退试用版本并跳过外部扩展？') == QMessageBox.StandardButton.Yes:
            key = marker.read_text('utf8')
            if re.fullmatch('[a-z][a-z0-9_-]{2,63}', key):
                finish(ModuleExtensionRegistry().root/key, False)
            os.environ['SURFACE_SAFE_MODE'] = '1'
            marker.unlink(missing_ok=True)
            return
        marker.unlink(missing_ok=True)
    errors = apply_changes()
    if errors:
        QMessageBox.warning(None, '插件切换失败', '\n'.join(errors))


def begin_load(entry, settings):
    if entry.get('builtin') or not entry.get('path'):
        return None
    marker = entry['path'].parent.parent/'.loading-plugin'
    if entry['path'].parent != ModuleExtensionRegistry().root:
        return None
    try:
        marker.write_text(entry['id'], encoding='utf8')
        prefix = f"extensions/{entry['id']}/"
        before = None
        if (transaction(entry['path'])/'.trial').exists():
            before = {key:settings.value(key) for key in settings.allKeys() if key.startswith(prefix)}
        return marker, settings, prefix, before
    except OSError:
        return None


def end_load(entry, marker, success):
    if marker:
        try:
            marker, settings, prefix, before = marker
            if not success and before is not None:
                settings.remove(prefix.rstrip('/'))
                for key, value in before.items():
                    settings.setValue(key, value)
                settings.sync()
            finish(entry['path'], success)
            marker.unlink(missing_ok=True)
        except OSError as exc:
            entry['status'] = f'插件事务待恢复：{exc}'
