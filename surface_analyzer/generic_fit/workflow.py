"""Declarative feature workflows; measured geometry is never stored as a recipe."""
from copy import deepcopy
import numpy as np

TYPE = 'SurfaceAnalyzerFeatureWorkflowRecipe'


def capture(module):
    if not module.frame:
        raise ValueError('请先建立并应用坐标系。')
    targets = [n for n in module.selected() if module.records[n]['snapshot'] is not None]
    if not targets:
        raise ValueError('请在左侧选择待转换的测量特征，隐藏项不会加入目标。')
    definitions, roles = [], {}
    for name, record in module.records.items():
        snapshot = record['snapshot']
        item = dict(name=name, kind=record['geometry'].kind)
        if snapshot is None:
            item.update(mode='construct', operands=list(record['operands']))
        elif snapshot.get('coordinate_input'):
            coordinate = snapshot['coordinate_input']
            if coordinate['frame'] != '机器坐标系':
                raise ValueError(f'{name}：流程首版请用机器坐标输入理论点；工件系理论点需要先定义建系依赖。')
            item.update(mode='theoretical', xyz_mm=coordinate['xyz_mm'].tolist())
        else:
            recipe = snapshot.get('single_recipe')
            if not recipe or not snapshot.get('source_path'):
                raise ValueError(f'{name}：缺少可重放的源文件参数，请从主控文件重新写入该特征。')
            role = f'input_{len(roles)+1:03d}'
            from pathlib import Path
            roles[role] = dict(label=name, filename=Path(snapshot['source_path']).name,
                               single_recipe=deepcopy(recipe))
            fitting = record.get('fitting', {})
            item.update(mode='measured', role=role, kind=fitting.get('kind',item['kind']),
                        reject=bool(fitting.get('reject',False)))
        definitions.append(item)
    frame = module.frame
    return dict(recipe_type=TYPE, schema_version=1, app_version=module.host.app_version,
                roles=roles, features=definitions,
                frame=dict(name=frame['name'], axes=list(frame['axes']), definition=deepcopy(frame['definition'])),
                targets=targets, angle_unit=module.unit.currentText(), angle_mode=module.angle_mode.currentText(),
                coordinate_policy='machine_inputs',
                note='ROI 与姿态操作按保存的单层参数重放；新数据须满足相同坐标约定，未自动补偿上料旋转。')


def apply_frame(module, definition):
    module.refresh()
    for combo, key in zip(module.sources, definition['definition']['source_keys']):
        index = combo.findData(key)
        if index < 0:
            raise ValueError(f'建系方向来源缺失：{key}')
        combo.setCurrentIndex(index)
    for combo, value in zip(module.axes, definition['axes']):
        combo.setCurrentText(value)
    origin = definition['definition']
    module.origin.setCurrentIndex(module.origin.findData(origin['origin_key']))
    for combo, value in zip(module.axis_origins, origin.get('axis_origins', ['machine']*3)):
        combo.setCurrentIndex(combo.findData(value))
    for field, value in zip(module.origin_inputs, origin['custom_origin']):
        field.setValue(value)
    if definition['name'] in module.frames:
        raise ValueError('流程坐标系已存在，请在空工作区重放，避免覆盖。')
    module.frame_name.setText(definition['name'])
    module.build_frame()
    if module.frame is None:
        raise ValueError('坐标系未能建立：'+module.note.text())


def select(module, names):
    from PyQt6.QtCore import QSignalBlocker
    targets = set(names)
    with QSignalBlocker(module.table):
        module.table.clearSelection()
        for row in range(module.table.rowCount()):
            if module.table.item(row, 0).text() in targets:
                for column in range(module.table.columnCount()):
                    module.table.item(row, column).setSelected(True)
    module.selection_changed()
