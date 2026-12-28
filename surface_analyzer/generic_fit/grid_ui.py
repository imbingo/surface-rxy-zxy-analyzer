"""Grid creation and export for the results tab."""
import json
from pathlib import Path
import tempfile
import numpy as np
from PyQt6.QtWidgets import QDialog, QDialogButtonBox, QFormLayout, QLabel, QLineEdit, QCheckBox
from surface_analyzer.workers import TaskCancelled
from .alignment import Feature
from .grid import MAX_INPUT, layout, interpolate


def source(module):
    names = module.selected()
    if len(names) == 1:
        rec = module.records[names[0]]
        if rec.get('snapshot') and rec['geometry'].kind in ('平面', '测点集') and 'grid' not in rec:
            return names[0], rec
    return None


def frame_info(module):
    f = module.frame
    return dict(name=f['name'], origin=f['origin'].tolist(), basis=f['basis'].tolist()) if f else dict(
        name='机器坐标系', origin=[0., 0., 0.], basis=np.eye(3).tolist())


def open_grid(module):
    pair = source(module)
    if not pair:
        return module.message('请选择一个可见的原始平面或测点集。')
    name, rec = pair
    snap = rec['snapshot']
    if not 3 <= len(snap['xyz']) <= MAX_INPUT:
        return module.message('网格插值支持 3 至 50000 个保留点，请先限定 ROI。')
    frame = frame_info(module)
    points = (snap['xyz']-np.array(frame['origin'])) @ np.array(frame['basis']).T
    template = getattr(module, '_grid_template', None)
    dialog = QDialog(module.grid_button)
    dialog.setWindowTitle('网格插值 · '+frame['name'])
    form = QFormLayout(dialog)
    sample = '（仅抽样点）' if snap['import_info'].get('sampled') else ''
    form.addRow(QLabel(f'{name} · {len(points):,} 个保留点{sample}'))
    reuse = QCheckBox('复用上次网格范围及间距')
    reuse.setEnabled(bool(template and template['frame'] == frame))
    if template and template['frame'] != frame:
        reuse.setToolTip('上次模板属于「'+template['frame']['name']+'」坐标系，切换后不可复用。')
    if template:
        form.addRow(reuse)
    steps = [QLineEdit('1') for _ in range(2)]
    for axis, field in zip('XY', steps):
        form.addRow(axis+' 间距 (mm)', field)
    exclude = QLineEdit()
    exclude.setPlaceholderText('xmin,ymin,xmax,ymax；多框用英文分号隔开')
    exclude.setMinimumWidth(310)
    form.addRow('排除框 (mm)', exclude)
    form.addRow(QLabel('线性插值 · 凸包外留空 · 不自动识别孔洞\n孔或台阶请排除或分区计算。与排除框相交的整片三角形留空。'))
    info = QLabel()
    form.addRow(info)
    buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
    form.addRow(buttons)
    buttons.accepted.connect(dialog.accept)
    buttons.rejected.connect(dialog.reject)
    options = {}

    def update():
        ok = buttons.button(QDialogButtonBox.StandardButton.Ok)
        ok.setEnabled(False)
        options.clear()
        try:
            spacing = tuple(float(f.text()) for f in steps)
            bounds, w, h = layout(points[:, :2], spacing, template['bounds'] if reuse.isChecked() else None)
            boxes = [list(map(float, part.split(','))) for part in exclude.text().split(';') if part.strip()]
            if len(boxes) > 32 or any(len(b)!=4 or not np.isfinite(b).all() or b[0]>=b[2] or b[1]>=b[3] for b in boxes):
                raise ValueError('请核对排除框坐标，最多 32 个。')
        except ValueError as exc:
            info.setText('请输入数字。' if 'convert' in str(exc) else str(exc))
            return
        options.update(spacing=spacing, bounds=bounds, boxes=boxes)
        info.setText(f'{w} × {h} · 预计工作内存约 {16+(w*h*144+len(points)*800)/2**20:.0f} MB')
        ok.setEnabled(True)

    def toggle(checked):
        for field, step in zip(steps, template['spacing']):
            field.setEnabled(not checked)
            field.setText(str(step))
        update()

    reuse.toggled.connect(toggle)
    for field in [*steps, exclude]:
        field.textChanged.connect(update)
    update()
    if dialog.exec() and options and source(module) and module.records.get(name) is rec and module.selected()==[name] and frame_info(module)==frame:
        start_grid(module, name, rec, frame, points, options)
    dialog.deleteLater()


def start_grid(module, name, rec, frame, points, options):
    from .multisurface import prepare
    snap = rec['snapshot']
    meta = dict(**options, frame=frame, source=name, source_path=str(snap.get('source_path','')),
                sampled=bool(snap['import_info'].get('sampled')), input_count=len(points),
                method='Delaunay linear', unit='mm', rows='increasing Y', columns='increasing X')

    def work(progress, cancelled):
        def check():
            if cancelled.is_set():
                raise TaskCancelled()
        local, z, status, _ = interpolate(points, **options, check=check, progress=progress)
        progress(90, '生成派生特征')
        xyz = local @ np.array(frame['basis']) + np.array(frame['origin'])
        feature = Feature('测点集', snap['frame_id'], xyz.mean(0),
                          preview=xyz[np.linspace(0,len(xyz)-1,min(len(xyz),2500),dtype=int)])
        snapshot = dict(xyz=xyz, frame_id=snap['frame_id'], source_path='',
            import_info={'selection_processed':True, 'estimated':True, 'grid':meta},
            filter={}, roi={}, transform_pipeline=(), manual_deletion={'deleted_point_indices':np.array([],int)},
            point_indices=np.flatnonzero(status))
        scope = f"插值估算 · {frame['name']} · 有效 {len(local):,}/{z.size:,} · 实测重合 {np.count_nonzero(status==1):,}"
        return dict(snapshot=snapshot, geometry=feature, surface=prepare(xyz,check), scope=scope,
                    grid=(meta,z,status), quality=None, fit=None)

    def accept(record):
        if module.selected()!=[name] or module.records.get(name) is not rec or frame_info(module)!=frame:
            return module.message('选择或坐标系已变，插值结果已丢弃。')
        module._grid_template = meta
        key = module.unique_name(name+' · 插值', '')
        module.records[key] = record
        module.refresh(select=key)
        module.message(key+' · '+record['scope'])
    module.host.run_task('网格插值', work, accept, on_error=module.message)


def export_grid(module):
    names = module.selected()
    if len(names)!=1 or 'grid' not in module.records[names[0]]:
        return
    meta, z, status = module.records[names[0]]['grid']
    path = module.host.save_path('导出生成坐标系矩阵 · '+meta['frame']['name'], '插值高度.csv', 'CSV (*.csv)')
    if not path:
        return
    target = Path(path)
    side = target.with_suffix('.grid.json')
    if side.exists():
        return module.message('同名 .grid.json 已存在，为保留原坐标标定请另选文件名。')

    def work(progress, cancelled):
        with tempfile.TemporaryDirectory(dir=target.parent) as folder:
            tmp = Path(folder)/'matrix'
            with tmp.open('w', encoding='utf-8') as out:
                for start in range(0,len(z),256):
                    if cancelled.is_set():
                        raise TaskCancelled()
                    progress(int(95*start/len(z)), '写入高度矩阵')
                    np.savetxt(out, z[start:start+256], delimiter=',', fmt='%.17g')
            payload = dict(meta, shape=z.shape, measured_indices=np.flatnonzero(status==1).tolist(),
                           status='NaN=NoData; measured_indices=row-major zero-based; other finite=estimated')
            if cancelled.is_set():
                raise TaskCancelled()
            with side.open('x', encoding='utf-8') as out:
                json.dump(payload, out, ensure_ascii=False)
            try:
                tmp.replace(target)
            except Exception:
                side.unlink()
                raise
    module.host.run_task('导出网格', work, lambda _: module.message('已导出矩阵及网格元数据。'), on_error=module.message)
