"""Measured surface operations. Never infer missing heights."""
import numpy as np
from surface_analyzer.workers import TaskCancelled
from .alignment import Feature

MAX_NODES = 1_000_000


def eligible(r):
    s = r.get('snapshot')
    return bool(s and 'xyz' in s and r['geometry'].kind in ('平面','测点集')
                and not {'operation','grid'}.intersection(r)
                and r.get('rigid_alignment',{}).get('quantity_kind','absolute_surface')=='absolute_surface')


def match_exact(target, source, audit=None, *, tolerance=0., check=lambda:None):
    """Accept only unambiguous matches within roundoff, in both directions."""
    from scipy.spatial import cKDTree
    a,b = target[:,:2],source[:,:2]
    scale = max(1., np.max(np.abs(a),initial=0.), np.max(np.abs(b),initial=0.))
    if not np.isfinite(tolerance) or tolerance<0:
        raise ValueError('XY 容差无效。')
    tol = max(tolerance,1e-12, 64*np.spacing(scale))
    check()
    left,right = cKDTree(a),cKDTree(b)
    check()
    dist,idx = right.query(a,k=2,distance_upper_bound=np.nextafter(tol,np.inf))
    check()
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
    from .measured_models import WEIGHTS
    factors = WEIGHTS[formula]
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
    from .surface_preview import configure
    try:
        configure(module)
    except ValueError as exc:
        module.message(str(exc))


def run_math(module,names,records,frame,formula,cross,options=None):
    from .multisurface import prepare
    from .measured_models import calculate
    from .support_domain import topology
    from .surface_preview import review
    title = '多面运算'
    opts = dict(options or {},confirmed=bool(cross))
    if 'modes' in opts:
        opts['modes'] = tuple(opts['modes'])
    def stamp(r):
        s = r['snapshot']
        return (id(s),s.get('source_id'),id(s.get('xyz')),id(s.get('point_indices')),
                id(s.get('scalar_mm')),id(s.get('matrix_rc')),id(r['geometry']),
                str(s.get('transform_pipeline')),str(s.get('filter')))
    captured = [stamp(r) for r in records]
    module._math_revision = revision = getattr(module,'_math_revision',0)+1

    def current():
        return (module._math_revision==revision and set(module.selected())==set(names)
                and frame_info(module)==frame and
                all(module.records.get(n) is r and stamp(r)==token
                    for n,r,token in zip(names,records,captured)))

    if not current():
        return module.message('来源或坐标系已变，请重新选择。')

    def work(progress,cancelled):
        def check():
            if cancelled.is_set():
                raise TaskCancelled()
        check()
        progress(10,'核对方向、基准和支持域')
        result,ids,absolute,meta = calculate(records,frame,formula,opts,check,cancelled)
        check()
        progress(75,'汇总支持域与有效点')
        anchor = records[0]['snapshot']
        snapshots = [r['snapshot'] for r in records]
        sampled = [bool(s['import_info'].get('sampled')) for s in snapshots]
        summary = '模型直接求值' if any(opts.get('modes',())) else '实测 XY 唯一匹配'
        meta.update(formula=formula,sources=names,frame=frame,unit='mm',sampled=sampled,
                    counts=[len(s['point_indices']) for s in snapshots],valid=len(ids),method=summary,
                    quantity_kind='absolute_surface' if absolute else 'scalar_delta',
                    alignment_provenance='user_confirmed_same_frame' if cross else 'same_source')
        local = result[ids]
        xyz = local@np.asarray(frame['basis'])+frame['origin'] if absolute else anchor['xyz'][ids].copy()
        if not np.isfinite(xyz).all() or not np.isfinite(local).all():
            raise ValueError('计算溢出，请核对输入坐标、单位和测点分布。')
        scope = ('绝对面' if absolute else '标量差值 · '+frame['name']) + f' · {formula} · {summary} · 有效 {len(ids)}/{len(result)}'
        if any(sampled):
            scope += ' · 含抽样'
        snapshot = dict(xyz=xyz,frame_id=anchor['frame_id'],source_path='',point_indices=anchor['point_indices'][ids],
                        import_info=dict(selection_processed=True,estimated=True,sampled=any(sampled)),
                        source_id=meta['source_id'],unit='mm',filter={},roi={},transform_pipeline=(),
                        manual_deletion={'deleted_point_indices':np.array([],int)})
        snapshot.update(topology(anchor,ids),quantity_kind=meta['quantity_kind'],
                        generation_frame=frame,direction=frame['basis'][2])
        snapshot['domain_flags'] = meta['flags'][ids]
        if not absolute:
            snapshot.update(anchor_xyz=snapshot.pop('xyz'),scalar_mm=local[:,2].copy())
        feature = None
        if len(ids):
            feature = Feature('测点集',anchor['frame_id'],xyz.mean(0),
                              preview=xyz[np.linspace(0,len(xyz)-1,min(len(xyz),2500),dtype=int)])
        record = dict(snapshot=snapshot,geometry=feature,operation=meta,scope=scope,
                      surface=prepare(xyz,check) if absolute and len(ids) else None,quality=None,fit=None)
        check()
        return record,result

    def accept(payload):
        record,result = payload
        if not current():
            return module.message('来源或坐标系已变，已丢弃计算结果。')
        if opts.get('preview') and not review(module,record,result):
            return
        if not current() or not record['operation']['valid']:
            return module.message('无有效点或来源已变，未生成特征。')
        key = module.unique_name(title+' · '+names[0], '')
        module.records[key] = record
        module.refresh(select=key)
        module.message(record['scope'])
    module.host.run_task(title,work,accept,on_error=module.message)
