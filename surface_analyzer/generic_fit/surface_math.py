"""Measured surface operations. Never infer missing heights."""
import numpy as np
from PyQt6.QtWidgets import QDialog, QDialogButtonBox, QFormLayout, QLabel, QCheckBox
from surface_analyzer.workers import TaskCancelled
from .alignment import Feature

MAX_NODES = 1_000_000


def eligible(r):
    s = r.get('snapshot')
    return bool(s and 'xyz' in s and r['geometry'].kind in ('平面','测点集')
                and not {'operation','grid'}.intersection(r)
                and r.get('rigid_alignment',{}).get('quantity_kind','absolute_surface')=='absolute_surface')


def match_exact(target, source, audit=None):
    """Accept only unambiguous matches within roundoff, in both directions."""
    from scipy.spatial import cKDTree
    a,b = target[:,:2],source[:,:2]
    scale = max(1., np.max(np.abs(a),initial=0.), np.max(np.abs(b),initial=0.))
    tol = max(1e-12, 64*np.spacing(scale))
    left,right = cKDTree(a),cKDTree(b)
    dist,idx = right.query(a,k=2,distance_upper_bound=tol)
    ids = np.flatnonzero(np.isfinite(dist[:,0]) & np.isinf(dist[:,1]))
    js = idx[ids,0]
    unique = ((left.query_ball_point(b[js],tol,return_length=True)==1) &
              (left.query_ball_point(a[ids],tol,return_length=True)==1) &
              (right.query_ball_point(b[js],tol,return_length=True)==1))
    matches = np.full(len(a),-1,dtype=np.int64)
    matches[ids[unique]] = js[unique]
    if audit is not None:
        audit.append(dict(tolerance_mm=float(tol), matched=int(unique.sum()),
                          max_xy_error_mm=float(dist[ids[unique],0].max(initial=0.))))
    return matches


def combine(surfaces, formula, check=lambda:None, audit=None):
    weights = {'A − B':(1,-1),'(A + B) / 2':(.5,.5),'A + B − C':(1,1,-1),
               'A − B + C':(1,-1,1),'A − (B + C) / 2':(1,-.5,-.5)}
    factors = weights[formula]
    if len(factors)!=len(surfaces):
        raise ValueError('公式与来源数量不符')
    target = surfaces[0]
    result = np.array(target, dtype=float, copy=True)
    result[:,2] *= factors[0]
    valid = np.ones(len(target),bool)
    for source, weight in zip(surfaces[1:],factors[1:]):
        check()
        indices = match_exact(target,source,audit)
        valid &= indices>=0
        result[valid,2] += weight*source[indices[valid],2]
    if not valid.any():
        raise ValueError('无唯一重合 XY，未匹配点不补值。')
    return result[valid],np.flatnonzero(valid),sum(factors)


def frame_info(module):
    f = module.frame
    return dict(name=f['name'], origin=f['origin'].tolist(), basis=f['basis'].tolist()) if f else dict(
        name='机器坐标系', origin=[0., 0., 0.], basis=np.eye(3).tolist())


def overlap_ratios(boxes):
    boxes = np.asarray(boxes)
    lower,upper = boxes[:,0],boxes[:,1]
    area = np.maximum(0.,upper.min(0)-lower.max(0)).prod()
    sizes = (upper-lower).prod(axis=1)
    return np.divide(area,sizes,out=np.zeros_like(sizes,dtype=float),where=sizes>0)


def open_math(module):
    from .module import NoWheelComboBox
    names = module.selected()
    if len(names) not in (2,3):
        return module.message('请选中运算所需的原始测量面。')
    records = [module.records[n] for n in names]
    if not all(map(eligible,records)):
        return module.message('请选择原始平面或测点集。')
    frame = frame_info(module)
    title = '多面运算'
    dialog = QDialog(module.math_button)
    dialog.setWindowTitle(title+' · '+frame['name'])
    form = QFormLayout(dialog)
    equation = NoWheelComboBox()
    equation.addItems(['A + B − C','A − B + C','A − (B + C) / 2'] if len(names)==3 else ['A − B','(A + B) / 2'])
    form.addRow('计算方式', equation)
    roles = ['A 目标面','B','C']
    picks = []
    for i, name in enumerate(names):
        combo = NoWheelComboBox()
        combo.addItems(names)
        combo.setCurrentIndex(i)
        form.addRow(roles[i],combo)
        picks.append(combo)
    form.addRow(QLabel('仅使用唯一重合的 XY，重复或未匹配点将排除。'))
    cross = len({r['snapshot']['frame_id'] for r in records})>1
    confirm = QCheckBox('已核对各来源坐标、单位、Z 朝向及共同基准')
    if cross:
        boxes = []
        for name,rec in zip(names,records):
            snap = rec['snapshot']
            points = (snap['xyz']-frame['origin']) @ np.asarray(frame['basis']).T
            boxes.append((points[:,:2].min(0),points[:,:2].max(0)))
            bounds = ' × '.join(f'{v.min():.5g}…{v.max():.5g}' for v in points[:,:2].T)
            label = QLabel(f"{bounds} mm · {snap.get('transform_pipeline',())}")
            label.setWordWrap(True)
            form.addRow(name,label)
        ratios = overlap_ratios(boxes)
        if not ratios.all():
            dialog.deleteLater()
            return module.message('各面 XY 包围盒无共同面积，无法确认对准。')
        form.addRow('共同面积占比', QLabel(' · '.join(f'{n} {v:.1%}' for n,v in zip(names,ratios))))
        form.addRow('当前 +Z（机器系）', QLabel(str(frame['basis'][2])))
        if ratios.min()<.5:
            confirm.setText('⚠ 重叠低于 50%，已核对共同基准、方向及低覆盖风险')
        form.addRow(confirm)
    if any(r['snapshot']['import_info'].get('sampled') for r in records):
        form.addRow(QLabel('含抽样数据，仅使用写入的保留点。'))
    buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
    form.addRow(buttons)
    buttons.accepted.connect(dialog.accept)
    buttons.rejected.connect(dialog.reject)
    def validate_roles():
        unique = len({p.currentIndex() for p in picks}) == len(names)
        buttons.button(QDialogButtonBox.StandardButton.Ok).setEnabled(unique and (not cross or confirm.isChecked()))
        buttons.setToolTip('' if unique else '每个角色须选择不同的面。')
    for pick in picks:
        pick.currentIndexChanged.connect(validate_roles)
    confirm.toggled.connect(validate_roles)
    validate_roles()
    dialog.setModal(True)
    try:
        if not dialog.exec() or (cross and not confirm.isChecked()):
            return
        order = [p.currentIndex() for p in picks]
        if len(set(order))!=len(names):
            return module.message('每个角色须选择不同的面。')
        run_math(module, [names[i] for i in order], [records[i] for i in order],
                 frame, equation.currentText(), cross)
    except ValueError as exc:
        module.message('请检查输入：'+str(exc))
    finally:
        dialog.deleteLater()


def run_math(module, names, records, frame, formula, cross):
    from .multisurface import prepare
    title = '多面运算'
    if not all(map(eligible,records)):
        return module.message('请选择绝对测量面。')

    def current():
        return (set(module.selected()) == set(names) and frame_info(module)==frame and
                all(module.records.get(n) is r for n,r in zip(names,records)))

    if not current():
        return module.message('来源或坐标系已变，请重新选择。')

    def work(progress, cancelled):
        def check():
            if cancelled.is_set():
                raise TaskCancelled()
        surfaces = []
        for rec in records:
            check()
            raw = rec['snapshot']['xyz']
            if not 1 <= len(raw) <= MAX_NODES or not np.isfinite(raw).all():
                raise ValueError('每面最多支持 100 万个有限点，请限制 ROI。')
            surfaces.append((raw-frame['origin']) @ np.array(frame['basis']).T)
        meta = dict(formula=formula, sources=names, frame=frame, unit='mm',
                    sampled=[bool(r['snapshot']['import_info'].get('sampled')) for r in records],
                    counts=list(map(len,surfaces)))
        progress(20,'核对唯一 XY')
        local, ids, total = combine(surfaces,formula,check,meta.setdefault('matching',[]))
        check()
        summary = '实测 XY 唯一匹配'
        meta.update(method=summary, quantity_kind='absolute_surface' if total else 'scalar_delta',
                    alignment_provenance='user_confirmed_same_frame' if cross else 'same_source')
        xyz = local @ np.asarray(frame['basis']) + frame['origin'] if total else records[0]['snapshot']['xyz'][ids].copy()
        meta['valid'] = len(ids)
        if not np.isfinite(xyz).all():
            raise ValueError('计算溢出，请核对输入坐标、单位和测点分布。')
        scope = ('绝对面' if total else '标量差值 · '+frame['name']) + f' · {formula} · {summary} · 有效 {len(ids)}/{len(surfaces[0])}'
        if any(meta['sampled']):
            scope += ' · 含抽样'
        feature = Feature('测点集', records[0]['snapshot']['frame_id'], xyz.mean(0),
                          preview=xyz[np.linspace(0,len(xyz)-1,min(len(xyz),2500),dtype=int)])
        snapshot = dict(xyz=xyz,frame_id=feature.frame_id,source_path='',point_indices=records[0]['snapshot']['point_indices'][ids],
                        import_info=dict(selection_processed=True,estimated=True,operation=meta),
                        filter={},roi={},transform_pipeline=(),
                        manual_deletion={'deleted_point_indices':np.array([],int)})
        if not total:
            snapshot.update(anchor_xyz=snapshot.pop('xyz'), scalar_mm=local[:,2].copy())
        return dict(snapshot=snapshot,geometry=feature,operation=meta,scope=scope,
                    surface=prepare(xyz,check) if total else None,quality=None,fit=None)

    def accept(record):
        if not current():
            return module.message('来源或坐标系已变，已丢弃计算结果。')
        key = module.unique_name(title+' · '+names[0], '')
        module.records[key] = record
        module.refresh(select=key)
        module.message(record['scope'])
    module.host.run_task(title,work,accept,on_error=module.message)
