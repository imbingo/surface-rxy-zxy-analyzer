import json
import pytest
import os
import subprocess
import sys
from pathlib import Path


@pytest.mark.parametrize("channel", ["vig-test", "image-association"])
def test_cli_profile_isolates_settings_recipes_and_bundles_vig(tmp_path, channel):
    script = '''
import json
from pathlib import Path
from PyQt6.QtCore import QSettings
import surface_analyzer.runtime_profile as rp
from surface_analyzer.module_extensions import module_extension_root
from surface_analyzer.format_extensions import extension_root
from surface_analyzer.recipe_library import RecipeLibrary
rp.RELEASE_CHANNEL = "stable"
assert rp.activate() is None
rp.RELEASE_CHANNEL = 'vig-test'
root=rp.activate()
assert rp.activate()==root
settings=rp.profile_settings('SurfaceRxyZxyAnalyzer','SurfaceAnalyzer')
settings.setValue('profile_test', 1)
settings.sync()
assert Path(settings.fileName()).is_relative_to(root)
assert module_extension_root()==root/'module_extensions'
assert extension_root()==root/'format_extensions'
assert RecipeLibrary().root==root/'recipes'
manifest=json.loads((module_extension_root()/'vig-image'/'extension.json').read_text(encoding='utf-8'))
assert manifest['version']=='1.5.0'
assert (module_extension_root()/'vig-image'/'matching_diagnostics.py').is_file()
print(json.dumps({'ok':True}))
'''
    script = script.replace("rp.RELEASE_CHANNEL = 'vig-test'", f"rp.RELEASE_CHANNEL = {channel!r}")
    env = dict(os.environ, SURFACE_ANALYZER_PROFILE_ROOT=str(tmp_path/'profile'))
    result = subprocess.run([sys.executable, '-c', script], env=env, text=True, capture_output=True, timeout=60)
    assert result.returncode == 0, result.stdout + result.stderr
    assert json.loads(result.stdout)['ok']
