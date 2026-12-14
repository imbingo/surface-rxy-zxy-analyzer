"""Guard the dependency boundary and legacy entry points."""
import importlib
from pathlib import Path
import subprocess
import sys


def test_numeric_jobs_without_gui():
    subprocess.run([sys.executable, '-c', """
import sys
import threading
for name in ('PyQt6', 'matplotlib', 'surface_analyzer.mixins', 'surface_analyzer.app'):
    sys.modules[name] = None

import numpy as np
from surface_analyzer import analyze_xyz
from surface_analyzer.gap_core import calculate_thickness
from surface_analyzer.parallel_core import compare_records
from surface_analyzer.task_control import TaskCancelled

x, y = np.indices((5, 6)).reshape(2, -1).astype(float)
z = .25*x - .5*y
def layer(x, z):
    return dict(name='sample', x=x, y=y, z=z, metrics=analyze_xyz(x, y, z).metrics)

stack = layer(x, z + 2)
base = layer(x + .1, z)
m = stack['metrics']
np.testing.assert_allclose([m['rx'], m['ry']], np.arctan([-.5, -.25])*1e6)
np.testing.assert_allclose(compare_records(layer(x,z), stack)['step_height'], 2)
config = dict(mode='manual', offsets={'base1': (-.1, 0)}, tolerance_mm=.01)
cancel = threading.Event()
for extra in (False, True):
    records = dict(stack=stack.copy(), base1=base.copy())
    if extra:
        records['base2'] = layer(x, np.ones_like(x))
        config['offsets']['base2'] = (0, 0)
    result, proposals = calculate_thickness(records, config, lambda *_: None, cancel)
    assert not proposals
    np.testing.assert_allclose(result['z'], np.full(x.shape, 2-int(extra)))
    np.testing.assert_array_equal(result['details']['base1_index'], np.arange(x.size))
cancel.set()
try:
    calculate_thickness(records, config, lambda *_: None, cancel)
except TaskCancelled:
    pass
else:
    raise AssertionError('cancellation ignored')
"""], cwd=Path(__file__).resolve().parents[1], check=True, timeout=60)


def test_legacy_extension_uses_one_engine():
    from surface_analyzer.generic_fit import engine
    legacy = importlib.import_module('extensions.generic-plane-fit.engine')
    assert legacy.fit_plane is engine.fit_plane
    root = Path(__file__).resolve().parents[1]
    installer = (root / 'installer/GenericPlaneFitExtension.iss').read_text(encoding='utf-8-sig')
    for source in (root / 'surface_analyzer/generic_fit').glob('*.py'):
        assert 'surface_analyzer\\generic_fit\\' + source.name in installer
