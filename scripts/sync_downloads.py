"""Keep the README and the current main Release's download tables in sync."""

import json
from pathlib import Path
import re
import subprocess
import sys


START = '<!-- downloads:start -->'
END = '<!-- downloads:end -->'
PRODUCTS = (
    ('主程序', 'SurfaceRxyZxyAnalyzer_Setup', '首次安装'),
    ('通用三维拟合', 'SurfaceAnalyzer_GenericPlaneFitExtension_Setup', '球心、孔圆心和三维拟合'),
    ('VIG 像面计算', 'SurfaceAnalyzer_VigImageExtension_Setup', 'VIG 像面分析'),
    ('Sensofar PLUX 读取', 'SurfaceAnalyzer_SensofarPLUX_Setup', '导入 .plux 文件'),
)


def download_table(latest, releases):
    stable = [release for release in releases if not release['draft'] and not release['prerelease']]
    lines = [
        '## 最新版 Windows 安装包',
        '',
        '| 项目 | 版本 | 下载 | 用途 |',
        '|---|---|---|---|',
    ]
    main_pattern = re.compile(r'SurfaceRxyZxyAnalyzer_Setup_V(\d+)\.(\d+)\.(\d+)\.exe')
    integrated = any(tuple(map(int, m.groups())) >= (5, 1, 9)
                     for asset in latest['assets']
                     if (m := main_pattern.fullmatch(asset['name'])))
    for name, prefix, purpose in PRODUCTS:
        if integrated and name in ('通用三维拟合', 'Sensofar PLUX 读取'):
            continue
        candidates = []
        pattern = re.compile(re.escape(prefix) + r'_V(\d+)\.(\d+)\.(\d+)\.exe')
        for release in ([latest] if name == '主程序' else stable):
            for asset in release['assets']:
                match = pattern.fullmatch(asset['name'])
                if match and asset['state'] == 'uploaded':
                    candidates.append((tuple(map(int, match.groups())),
                                       release['published_at'], asset['browser_download_url']))
        if not candidates:
            raise ValueError(f'找不到已发布的 {name} 安装包，请检查 Release 附件。')
        version, _, url = max(candidates)
        version_text = '.'.join(map(str, version))
        lines.append(f'| {name} | {version_text} | [下载 Setup]({url}) | {purpose} |')

    if integrated:
        lines.extend(('', '主程序已内置通用三维拟合和 PLUX/ASC/DATX 读取，无需安装对应旧扩展。VIG 按需安装；升级前退出主程序。'))
    else:
        lines.extend(('', '首次使用先安装主程序，再按需安装扩展。单独更新扩展时，退出主程序，'
                      '运行对应的 Setup，然后重新打开软件。'))
    return '\n'.join(lines)


def replace_table(body, table):
    block = f'{START}\n{table}\n{END}'
    if START not in body and END not in body:
        return block + '\n\n' + body if body else block + '\n'
    if body.count(START) != 1 or body.count(END) != 1 or body.index(START) > body.index(END):
        raise ValueError('下载表标记不完整或重复。')
    start = body.index(START)
    end = body.index(END) + len(END)
    return body[:start] + block + body[end:]


def github_json(*args):
    return json.loads(subprocess.check_output(['gh', 'api', *args], encoding='utf-8'))


def main(repo, output):
    latest = github_json(f'repos/{repo}/releases/latest')
    pages = github_json('--paginate', '--slurp', f'repos/{repo}/releases?per_page=100')
    table = download_table(latest, [release for page in pages for release in page])

    readme = Path('README.md')
    readme.write_text(replace_table(readme.read_text(encoding='utf-8'), table), encoding='utf-8')

    body = latest['body'] or ''
    updated = replace_table(body, table)
    if updated != body:
        Path(output).write_text(json.dumps({'body': updated}, ensure_ascii=False), encoding='utf-8')
        print(latest['id'])


if __name__ == '__main__':
    main(*sys.argv[1:])
