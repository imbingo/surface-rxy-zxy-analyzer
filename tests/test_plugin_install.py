import hashlib
import json
from zipfile import ZipFile

import pytest

from surface_analyzer.plugin_install import (stage, uninstall, apply_changes,
                                             finish, managed, transaction)


@pytest.fixture
def package(monkeypatch, tmp_path):
    monkeypatch.setenv('SURFACE_ANALYZER_PROFILE_ROOT', str(tmp_path/'profile'))
    def make(version='1.0.0', extra=None, corrupt=False, kind='module'):
        entry = '__init__.py' if kind == 'module' else 'reader.py'
        manifest = dict(id='example', type=kind, entrypoint=entry, name='test',
                        api_version=1, minimum_app_version='5.0.0', version=version)
        if kind == 'format':
            manifest['suffixes'] = ['.abc']
        files = {'extension.json': json.dumps(manifest).encode(), entry: b'pass'}
        path = tmp_path/'package.zip'
        with ZipFile(path,'w') as archive:
            for name, body in files.items():
                archive.writestr('example/'+name,body)
            archive.writestr('example/checksums.json', json.dumps({} if corrupt else {
                k: hashlib.sha256(v).hexdigest() for k,v in files.items()}))
            if extra:
                archive.writestr(extra,'bad')
        return path
    return make


@pytest.mark.parametrize('kind', ['module','format'])
def test_switch(package, kind):
    def install(version):
        return stage(package(version,kind=kind), lambda *_: True)
    target = install('1.0.0')
    assert not target.exists()
    assert not apply_changes()
    assert managed(target)
    finish(target, True)
    with pytest.raises(ValueError):
        install('1.0.0')
    (target/'disabled').touch()
    install('2.0.0')
    assert not apply_changes()
    assert (target/'disabled').exists()
    assert not apply_changes()
    finish(target, False)
    assert '1.0.0' in (target/'extension.json').read_text()
    install('2.0.0')
    assert not apply_changes()
    finish(target, True)
    assert '2.0.0' in (target/'extension.json').read_text()
    uninstall(target)
    assert target.exists()
    assert not apply_changes()
    assert not target.exists()


@pytest.mark.parametrize('extra', ['../extra','example/CON','example/Extension.json',
                                    'example/d:/bad','example/../../other',None])
def test_invalid_zip(package,extra):
    with pytest.raises(ValueError):
        stage(package(extra=extra,corrupt=not extra), lambda *_: True)


def test_cancel_and_staging_corruption(package):
    assert stage(package(), lambda *_: False) is None
    target = stage(package(), lambda *_: True)
    (transaction(target)/target.name/'__init__.py').write_text('bad')
    assert apply_changes()
    assert not target.exists()


def test_lazy_window_failure_restores_old_version(package, tmp_path):
    from pathlib import Path
    from PyQt6.QtCore import QSettings
    from PyQt6.QtWidgets import QApplication
    from surface_analyzer.app import SurfaceAnalyzerPro

    def build(version, broken):
        folder = Path(__file__).parents[1]/'sdk/template/hello-layer'
        files = {name:(folder/name).read_bytes() for name in ('__init__.py','extension.json','icon.png')}
        files['extension.json'] = files['extension.json'].replace(b'1.0.0', version.encode())
        if broken:
            files['__init__.py'] += b'\ndef create_module(host):\n    host.set_setting("pref","bad")\n    raise RuntimeError("broken")\n'
        zip_path = tmp_path/'test.zip'
        with ZipFile(zip_path, 'w') as archive:
            for key, body in files.items():
                archive.writestr('hello-layer/'+key,body)
            archive.writestr('hello-layer/checksums.json',json.dumps({
                k:hashlib.sha256(v).hexdigest() for k,v in files.items()}))
        return stage(zip_path, lambda *_: True)

    app = QApplication.instance() or QApplication([])
    settings = QSettings(str(tmp_path/'settings.ini'), QSettings.Format.IniFormat)
    settings.setValue('extensions/hello-layer/pref','abc')
    for version, broken in [('1.0.0',False),('2.0.0',True)]:
        target = build(version, broken)
        assert not apply_changes()
        window = SurfaceAnalyzerPro(settings=settings)
        try:
            assert 'hello-layer' in window.pending_modules
            assert transaction(target).exists()
            assert (window.ensure_module_loaded('hello-layer') is None) == broken
            assert not transaction(target).exists()
            assert '1.0.0' in (target/'extension.json').read_text()
            assert settings.value('extensions/hello-layer/pref') == 'abc'
        finally:
            window.close()
            window.deleteLater()
            app.processEvents()
