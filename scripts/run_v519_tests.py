"""Partition the complete test directory for V5.1.9 Windows validation."""
import argparse
from pathlib import Path
import subprocess
import sys


def group(name):
    if any(k in name for k in ('optical','image_location','format','import','file_workspace','workspace_cache','v519')):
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
    parser.add_argument('group',choices=['instruments','interface','features','vig','core','core-a','core-b'])
    args=parser.parse_args()
    selected_group='core' if args.group.startswith('core') else args.group
    paths=[str(p) for p in sorted(Path('tests').glob('test_*.py')) if group(p.name)==selected_group]
    if args.group in ('core-a','core-b'):
        offset=0 if args.group=='core-a' else 1
        paths=paths[offset::2]
    print(args.group, len(paths), 'test files', flush=True)
    if not paths:raise SystemExit('No test files selected')
    raise SystemExit(subprocess.call([sys.executable,'-X','faulthandler','-m','pytest','-v','--timeout=240',
        '--timeout-method=thread','--maxfail=5',*paths]))
