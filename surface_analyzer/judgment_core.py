"""UI-independent measurement limits and verdicts."""
import math

# key, 显示名, 单位, 适用范围（surface: 单层/胶厚平面指标；parallel: 平行度）
JUDGMENT_ITEMS = (
    ('rx', '|Rx|', 'µrad', 'surface'),
    ('ry', '|Ry|', 'µrad', 'surface'),
    ('pv', '平面残差 PV', 'µm', 'surface'),
    ('ttv', 'TTV·Z极差', 'µm', 'surface'),
    ('p97_half', 'VIG · P97/2', 'µm', 'vig'),
    ('parallel', '平行度·合成夹角', 'µrad', 'parallel'),
)
ABSOLUTE_KEYS = {'rx', 'ry'}
VERDICT_TEXT = {'pass': '合格', 'fail': '不合格', 'pending': '--', 'unset': '未设规格'}
VERDICT_COLOR = {'pass': '#15803d', 'fail': '#b42318', 'pending': '#8a94a0', 'unset': '#8a94a0'}


def _finite(value):
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def normalize_judgment_spec(data):
    data = data if isinstance(data, dict) else {}
    spec = {}
    for key, *_ in JUDGMENT_ITEMS:
        limit = _finite(data.get(key))
        spec[key] = limit if limit is not None and limit >= 0 else None
    return spec


def judge_measurements(values, spec, scope, keys=None):
    """返回 {'verdict': pass|fail|pending|unset, 'items': [...], 'failed': [key, ...]}。"""
    spec = normalize_judgment_spec(spec)
    values = values or {}
    selected_keys = None if keys is None else set(keys)
    items = []
    for key, label, unit, item_scope in JUDGMENT_ITEMS:
        applies = item_scope == scope or (item_scope == 'vig' and scope == 'surface'
                                          and selected_keys is not None and key in selected_keys)
        if (not applies or spec[key] is None
                or (selected_keys is not None and key not in selected_keys)):
            continue
        value = _finite(values.get(key))
        ok = None
        if value is not None:
            ok = (abs(value) if key in ABSOLUTE_KEYS else value) <= spec[key]
        items.append({'key': key, 'label': label, 'unit': unit,
                      'value': value, 'limit': spec[key], 'ok': ok})
    failed = [item['key'] for item in items if item['ok'] is False]
    if not items:
        verdict = 'unset'
    elif failed:
        verdict = 'fail'
    elif any(item['ok'] is None for item in items):
        verdict = 'pending'
    else:
        verdict = 'pass'
    return {'verdict': verdict, 'items': items, 'failed': failed}


def judgment_lines(result):
    lines = []
    for item in result['items']:
        state = '待测' if item['ok'] is None else '合格' if item['ok'] else '不合格'
        value = '--' if item['value'] is None else f"{item['value']:.3f}"
        lines.append(f"{item['label']}  {value} / ≤ {item['limit']:g} {item['unit']}  {state}")
    return lines


def judgment_summary(result):
    """报告用的一行摘要；未设规格时返回空字符串。"""
    if result['verdict'] == 'unset':
        return ''
    text = f"结果判定  {VERDICT_TEXT[result['verdict']]}"
    if result['failed']:
        labels = [item['label'] for item in result['items'] if item['key'] in result['failed']]
        text += f"（{'、'.join(labels)}）"
    return text
