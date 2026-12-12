"""Partition the complete test directory for V5.1.9 Windows validation."""
import argparse
from pathlib import Path
import subprocess
import sys


def group(name):
    if any(k in name for k in ('optical','format','import','file_workspace','workspace_cache','v519')):
        return 'instruments'
    if any(k in name for k in ('roi','theme','color','workspace_navigation','edit_history','v518')):
        return 'interface'
    if any(k in name for k in ('generic','feature','module_extension','matrix_level')):
        return 'features'
    if 'vig' in name:
        return 'vig'
    return 'core'


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('group',choices=['instruments','interface','features','vig','core'])
    args=parser.parse_args()
    paths=[str(p) for p in sorted(Path('tests').glob('test_*.py')) if group(p.name)==args.group]
    print(args.group, len(paths), 'test files', flush=True)
    if not paths:raise SystemExit('No test files selected')
    raise SystemExit(subprocess.call([sys.executable,'-m','pytest','-q','--timeout=240',
        '--timeout-method=thread','--maxfail=5',*paths]))
