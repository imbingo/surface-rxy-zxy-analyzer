"""Explicit surface operands and a read-only support preview."""
import numpy as np
from PyQt6 import QtWidgets as W, QtCore as C
from surface_analyzer.widgets import NoWheelDoubleSpinBox
from .surface_math import frame_info, overlap_ratios, run_math
from .measured_models import COMPENSATE, MODES, WEIGHTS, operand, scalar, normal_in_frame, needs_confirmation
from .support_domain import FLAGS


def configure(module):
    from .module import NoWheelComboBox
    names = sorted(module.selected(),key=lambda n:scalar(module.records[n]))
    records = [module.records[n] for n in names]
    if len(names) not in (2,3) or not all(map(operand,records)):
        raise ValueError('请勾选两个或三个测量面。')
    compensation = any(map(scalar,records))
    if compensation and list(map(scalar,records))!=[False,True]:
        raise ValueError('标量只能同向补偿一个绝对面。')
    frame = frame_info(module)
    boxes,lines = [],[]
    for name,r in zip(names,records):
        snap = r['snapshot']
        xyz = snap['anchor_xyz'] if scalar(r) else snap['xyz']
        xy = (xyz-frame['origin'])@np.asarray(frame['basis'])[:2].T
        boxes.append((xy.min(0),xy.max(0)))
        lines.append(f"{name} · {snap.get('source_path','')} · {snap.get('transform_pipeline',())}")
    ratios = overlap_ratios(boxes)
    if not ratios.all():
        raise ValueError('各面 XY 包围盒无共同面积，无法确认对准。')
    cross = needs_confirmation(records)
    dialog = W.QDialog(module.math_button)
    dialog.setWindowTitle('多面运算 · '+frame['name'])
    dialog.resize(540,420)
    form = W.QFormLayout(dialog)
    formula = NoWheelComboBox()
    formula.addItems([COMPENSATE] if compensation else [f for f,w in WEIGHTS.items() if len(w)==len(names)])
    form.addRow('计算方式',formula)
    picks,modes = [],[]
    for i in range(len(names)):
        pick,mode = NoWheelComboBox(),NoWheelComboBox()
        pick.addItems(names)
        pick.setMinimumContentsLength(8)
        pick.setSizeAdjustPolicy(W.QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        pick.setCurrentIndex(i)
        pick.setEnabled(not compensation)
        mode.addItems(['同向补偿'] if i and compensation else MODES if i else ['实测目标'])
        mode.setEnabled(bool(i and not compensation))
        row = W.QHBoxLayout()
        row.addWidget(pick,1)
        row.addWidget(mode)
        form.addRow('ABC'[i],row)
        picks.append(pick)
        modes.append(mode)
    details = W.QPlainTextEdit()
    details.setReadOnly(True)
    details.setMaximumHeight(85)
    details.setPlainText('当前 +Z（机器系）'+str(frame['basis'][2])+'\n'+'\n'.join(
        f'{ratio:.1%} 重叠 · {line}' for ratio,line in zip(ratios,lines)))
    form.addRow(details)
    tolerance,span = NoWheelDoubleSpinBox(),NoWheelDoubleSpinBox()
    for spin,suffix,label in ((tolerance,' µm','仅舍入'),(span,' mm','按局部点距')):
        spin.setDecimals(6)
        spin.setMaximum(1e6)
        spin.setSuffix(suffix)
        spin.setSpecialValueText(label)
    form.addRow('实测 XY 容差',tolerance)
    form.addRow('散点最大跨距',span)
    outer = W.QCheckBox('诊断外包框外的模型值（不参与正式结果）')
    form.addRow(outer)
    note = W.QLabel()
    note.setWordWrap(True)
    form.addRow(note)
    confirm = W.QCheckBox('已核对共同基准、单位、方向和覆盖风险')
    form.addRow(confirm)
    buttons = W.QDialogButtonBox(W.QDialogButtonBox.StandardButton.Ok|W.QDialogButtonBox.StandardButton.Cancel)
    ok = buttons.button(W.QDialogButtonBox.StandardButton.Ok)
    buttons.accepted.connect(dialog.accept)
    buttons.rejected.connect(dialog.reject)
    form.addRow(buttons)

    def validate(*_):
        notes = []
        blocked = False
        if ratios.min()<.5:
            notes.append('⚠ 重叠低于 50%')
        if any(r['snapshot']['import_info'].get('sampled') for r in records):
            notes.append('含抽样，仅使用已写入的点')
        if any(m.currentIndex() for m in modes):
            notes.append('散点边界按几何估计，孔洞或分区不明时请先限定 ROI')
        for pick,mode in zip(picks,modes):
            if mode.currentIndex()==1:
                try:
                    nz = normal_in_frame(records[pick.currentIndex()],frame)[2]
                    notes.append(f'|nz′| = {nz:.4f}')
                    if nz<.25:
                        notes.append('近竖直，不能沿 Z′ 求交')
                        blocked = True
                    elif nz<.5:
                        notes.append('⚠ 斜率较大，求交误差放大')
                except ValueError as exc:
                    notes.append(str(exc))
                    blocked = True
        note.setText(' · '.join(notes))
        confirm.setVisible(cross or bool(notes))
        ok.setText('预览支持域' if any(m.currentIndex() for m in modes) else '生成新特征')
        ok.setEnabled(not blocked and len({p.currentIndex() for p in picks})==len(picks)
                      and (not (cross or notes) or confirm.isChecked()))

    def reset(*_):
        confirm.setChecked(False)
        validate()
    for widget in picks+modes:
        widget.currentIndexChanged.connect(reset)
    for widget in (span,tolerance):
        widget.valueChanged.connect(reset)
    outer.toggled.connect(reset)
    confirm.toggled.connect(validate)
    validate()
    try:
        if not dialog.exec() or not ok.isEnabled():
            return
        order = [p.currentIndex() for p in picks]
        selected = [m.currentIndex() for m in modes]
        run_math(module,[names[i] for i in order],[records[i] for i in order],frame,
                 formula.currentText(),confirm.isChecked(),
                 dict(modes=selected,span=span.value(),outer=outer.isChecked(),
                      tolerance=tolerance.value()/1000,preview=any(selected)))
    finally:
        dialog.deleteLater()


def review(module,record,result):
    from matplotlib.figure import Figure
    from surface_analyzer.theme import ThemedFigureCanvas
    meta = record['operation']
    dialog = W.QDialog(module.math_button)
    dialog.setWindowTitle('支持域预览 · '+meta['frame']['name'])
    dialog.resize(570,440)
    layout = W.QVBoxLayout(dialog)
    layout.addWidget(W.QLabel(record['scope']))
    counts = [f"{'ABC'[i]} {t['mode']} · 排除 {np.count_nonzero(t['flags']>=2)}"
              for i,t in enumerate(meta['terms'])]
    layout.addWidget(W.QLabel('   '.join(counts)))
    canvas = ThemedFigureCanvas(Figure(figsize=(5,3),layout='constrained'))
    canvas.setMinimumSize(220,150)
    layout.addWidget(canvas)
    ax = canvas.figure.subplots()
    for k,label in enumerate(['实测','模型域内','诊断外推','无效']):
        ids = np.flatnonzero(meta['flags']==k)
        if len(ids):
            shown = ids[::max(1,(len(ids)+9999)//10000)]
            ax.scatter(*result[shown,:2].T,s=4,label=f'{label} {len(ids)} ({len(ids)/len(result):.1%})')
    ax.set(xlabel='X′ (mm)',ylabel='Y′ (mm)',aspect='equal')
    ax.legend(fontsize=8)
    layout.addWidget(W.QLabel('图形分层抽样显示 · 统计使用全部 A 点 · 外推与无效点不写入'))
    row = W.QHBoxLayout()
    export = W.QPushButton('诊断 CSV…')
    row.addWidget(export)
    row.addStretch()
    buttons = W.QDialogButtonBox(W.QDialogButtonBox.StandardButton.Ok|W.QDialogButtonBox.StandardButton.Cancel)
    ok = buttons.button(W.QDialogButtonBox.StandardButton.Ok)
    ok.setText('生成新特征')
    ok.setEnabled(bool(meta['valid']))
    buttons.accepted.connect(dialog.accept)
    buttons.rejected.connect(dialog.reject)
    row.addWidget(buttons)
    layout.addLayout(row)
    def save():
        path,_ = W.QFileDialog.getSaveFileName(dialog,'导出诊断','support.csv','CSV (*.csv)')
        if path:
            save_diagnostics(dialog,path,meta,result)
    export.clicked.connect(save)
    try:
        return dialog.exec() and ok.isEnabled()
    finally:
        dialog.deleteLater()


def save_diagnostics(parent,path,meta,result):
    import csv
    import io
    stream = C.QSaveFile(path)
    if not stream.open(C.QIODevice.OpenModeFlag.WriteOnly):
        W.QMessageBox.warning(parent,'导出失败',stream.errorString())
        return
    progress = W.QProgressDialog('导出诊断','取消',0,len(result),parent)
    progress.setAutoClose(False)
    progress.setAutoReset(False)
    progress.setWindowModality(C.Qt.WindowModality.WindowModal)
    timer = C.QTimer(progress)
    terms = meta['terms']
    def write_block():
        start = max(0,progress.value())
        end = min(start+2048,len(result))
        chunk = io.StringIO()
        writer = csv.writer(chunk)
        if not start:
            chunk.write(chr(0xfeff))
            writer.writerow(['A_id','X_mm','Y_mm',meta['quantity_kind']+'_mm','status']+
                            list('ABC'[:len(terms)])+['reason'])
        for i in range(start,end):
            x,y,z = result[i]
            flag = meta['flags'][i]
            reasons = [t['reason'] for t in terms if t['flags'][i]==3]
            writer.writerow([terms[0]['source_indices'][i],x,y,z if flag<3 else '',FLAGS[flag]]+
                            [FLAGS[t['flags'][i]] for t in terms]+[' / '.join(reasons)])
        payload = chunk.getvalue().encode('utf-8')
        if stream.write(payload)!=len(payload):
            timer.stop()
            progress.reject()
        elif end==len(result):
            timer.stop()
            progress.accept()
        else:
            progress.setValue(end)
    timer.timeout.connect(write_block)
    progress.canceled.connect(progress.reject)
    timer.start(1)
    done = progress.exec()
    timer.stop()
    if not done:
        stream.cancelWriting()
    if (done and not stream.commit()) or stream.error()!=C.QFileDevice.FileError.NoError:
        W.QMessageBox.warning(parent,'导出失败',stream.errorString())
    progress.deleteLater()
