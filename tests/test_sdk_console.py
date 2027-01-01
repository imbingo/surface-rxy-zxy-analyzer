"""Exercise the delivered SDK without repository imports under a legacy stream."""
from pathlib import Path
import os
import subprocess
import sys
import zipfile


def test_standalone_sdk_chinese_progress(tmp_path):
    root = Path(__file__).resolve().parents[1]
    subprocess.run([sys.executable, '-I', str(root/'sdk/build.py')],
                   cwd=tmp_path, check=True)
    with zipfile.ZipFile(tmp_path/'Surface-Plugin-SDK.zip') as archive:
        archive.extractall(tmp_path/'sdk')
    runner = (
        "import io,runpy,sys;"
        "sys.stdout=io.TextIOWrapper(sys.stdout.buffer,encoding='cp1252');"
        "sys.stderr=io.TextIOWrapper(sys.stderr.buffer,encoding='cp1252');"
        "sys.argv=['tool.py','smoke','examples/quadratic-modes'];"
        "runpy.run_path('tool.py',run_name='__main__')"
    )
    env = dict(os.environ, QT_QPA_PLATFORM='offscreen')
    env.pop('PYTHONPATH', None)
    result = subprocess.run([sys.executable, '-I', '-c', runner], cwd=tmp_path/'sdk',
                            env=env, capture_output=True, timeout=60)
    assert result.returncode == 0, result.stderr.decode('utf-8', errors='replace')
    text = result.stdout.decode('utf-8')
    assert '拟合参考面' in text and '完成' in text
    assert 'OK quadratic-modes' in text
