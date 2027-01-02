"""Evaluate explicit frozen representations at measured A positions only."""
from uuid import uuid4
import numpy as np
from scipy.spatial import cKDTree
from surface_analyzer.polynomial import fit_polynomial_surface, evaluate_polynomial_surface
from .support_domain import MODEL, OUTSIDE, INVALID, FLAGS, blocks, support

WEIGHTS = {'A − B':(1,-1),'(A + B) / 2':(.5,.5),'A + B − C':(1,1,-1),
           'A − B + C':(1,-1,1),'A − (B + C) / 2':(1,-.5,-.5)}
COMPENSATE = 'A + 同向补偿 B'
MODES = ('实测','已有平面','一阶高度','二阶高度','三阶高度')


def scalar(record):
    return record.get('operation',{}).get('quantity_kind')=='scalar_delta'


def operand(record):
    snap = record.get('snapshot')
    if not snap or 'grid' in record or record['geometry'].kind not in ('平面','测点集'):
        return False
    kind = snap.get('quantity_kind')
    if kind is not None and kind!=('scalar_delta' if scalar(record) else 'absolute_surface'):
        return False
    if scalar(record):
        return 'anchor_xyz' in snap and 'scalar_mm' in snap
    return ('xyz' in snap and record.get('operation',{}).get('quantity_kind','absolute_surface')=='absolute_surface'
            and record.get('rigid_alignment',{}).get('quantity_kind','absolute_surface')=='absolute_surface')


def coordinates(record,frame):
    snap = record['snapshot']
    basis = np.asarray(frame['basis'])
    if scalar(record):
        op = record['operation']
        direction = op.get('direction',op['frame']['basis'][2])
        if not np.allclose(direction,basis[2],rtol=0,atol=1e-12):
            raise ValueError('标量方向不同，须从来源按当前方向重新计算。')
        xyz = (snap['anchor_xyz']-frame['origin'])@basis.T
        xyz[:,2] = snap['scalar_mm']
    else:
        xyz = (snap['xyz']-frame['origin'])@basis.T
    if snap.get('unit','mm')!='mm' or not np.isfinite(xyz).all() or not 1<=len(xyz)<=1_000_000:
        raise ValueError('每面限 1 至 100 万个有限测点，单位须为 mm。')
    return xyz


def normal_in_frame(record,frame):
    feature = record['geometry']
    if feature.kind!='平面' or feature.direction is None:
        raise ValueError('此来源没有已拟合的几何平面。')
    n = np.asarray(frame['basis'])@feature.direction
    size = np.linalg.norm(n)
    if not np.isfinite(size) or size<1e-12:
        raise ValueError('法向无效。')
    n /= size
    return n if n[2]>=0 else -n


def model_values(record,points,target,mode,frame,span,allow_outer,confirmed,check):
    snap = record['snapshot']
    xy = points[:,:2]
    tree = cKDTree(xy)
    for sl in blocks(len(points),check):
        d,j = tree.query(xy[sl],k=2)
        if np.any(d[:,1]<=1e-12):
            raise ValueError('模型来源包含重复 XY 或多值高度，须先分面或切换坐标系。')
    if mode==1:
        n = normal_in_frame(record,frame)
        if n[2]<.25:
            raise ValueError('平面接近竖直，|nz′| < 0.25，禁止沿 Z′ 求交。')
        if n[2]<.5 and not confirmed:
            raise ValueError('⚠ |nz′| < 0.5，误差放大，请明确确认。')
        center = (record['geometry'].point-frame['origin'])@np.asarray(frame['basis']).T
        params = dict(normal=n,center=center)
    elif mode in (2,3,4):
        params = fit_polynomial_surface(*points.T,mode-1,check_stability=True)
    else:
        raise ValueError('未知模型')
    query = target.copy()
    for sl in blocks(len(query),check):
        q = query[sl]
        if mode==1:
            q[:,2] = center[2]-(q[:,:2]-center[:2])@n[:2]/n[2]
        else:
            q[:,2] = evaluate_polynomial_surface(params,*q[:,:2].T)
    if not np.isfinite(query).all():
        raise ValueError('模型求值溢出。')
    inside = support(snap,points,query,frame,span,check)
    flags = np.where(inside,MODEL,INVALID).astype(np.uint8)
    if allow_outer:
        exterior = ((query[:,:2]<xy.min(0))|(query[:,:2]>xy.max(0))).any(1)
        flags[exterior&~inside] = OUTSIDE
    return query[:,2],flags,params


def _isolated_model(folder,record,array_keys,*args):
    from pathlib import Path
    def load(key):
        return np.load(Path(folder)/(key+'.npy'),mmap_mode='r',allow_pickle=False)
    for key in array_keys:
        record['snapshot'][key] = load(key)
    return model_values(record,load('points'),load('target'),*args,lambda:None)


def evaluate_operand(record,points,target,mode,frame,options,check,cancel):
    args = (points,target,mode,frame,options.get('span',0),options.get('outer',False),
            options.get('confirmed',False))
    if cancel is None or max(len(points),len(target))<100_000:
        return model_values(record,*args,check)
    from surface_analyzer.workers import run_in_subprocess
    fields = ('matrix_rc','domain_calibration','matrix_required','domain_roi','roi',
              'domain_inverse','partition','xyz','domain_deleted_xy')
    data = {k:record['snapshot'][k] for k in fields if k in record['snapshot']}
    if 'matrix_rc' not in data or 'domain_calibration' in data:
        data.pop('xyz',None)
    subset = dict(geometry=record['geometry'],snapshot=data)
    # Avoid blocking spawn on a pipe full of arrays while the child imports Qt.
    from tempfile import TemporaryDirectory
    from pathlib import Path
    with TemporaryDirectory(prefix='surface-domain-') as folder:
        keys = [k for k,v in data.items() if isinstance(v,np.ndarray)]
        arrays = {k:data.pop(k) for k in keys}
        for key,array in dict(arrays,points=points,target=target).items():
            check()
            np.save(Path(folder)/(key+'.npy'),array,allow_pickle=False)
        check()
        return run_in_subprocess(_isolated_model,args=(folder,subset,keys,*args[2:]),
                                 cancel_event=cancel,timeout_s=300,stage='拟合与支持域')


def needs_confirmation(records):
    s = [r['snapshot'] for r in records]
    return (len({r['frame_id'] for r in s})>1
            or len({str(r.get('transform_pipeline',())) for r in s})>1
            or len({r.get('source_path','') for r in s})>1)


def calculate(records,frame,formula,options,check,cancel=None):
    from .surface_math import match_exact,overlap_ratios
    compensating = formula==COMPENSATE
    weights = (1,1) if compensating else WEIGHTS.get(formula)
    expected = [False,True] if compensating else [False]*len(records)
    if (not weights or len(weights)!=len(records) or not all(map(operand,records))
            or list(map(scalar,records))!=expected):
        raise ValueError('物理量或公式不合法，绝对面不可直接相加。')
    modes = options.get('modes',[0]*len(records))
    if len(modes)!=len(records) or modes[0] or (compensating and modes[1]):
        raise ValueError('A 必须为实测位置，补偿量不得重新拟合。')
    cross = needs_confirmation(records)
    if cross and not options.get('confirmed'):
        raise ValueError('请先核对跨来源的共同基准。')
    surfaces = [coordinates(r,frame) for r in records]
    ratios = overlap_ratios([(p[:,:2].min(0),p[:,:2].max(0)) for p in surfaces])
    if not ratios.all() or (ratios.min()<.5 and not options.get('confirmed')):
        raise ValueError('无共同面积或未确认低重叠风险。')
    a = surfaces[0]
    result = a.copy()
    audit,terms = [],[]
    combined = np.zeros(len(a),np.uint8)
    for k,(r,p,mode,weight) in enumerate(zip(records,surfaces,modes,weights)):
        check()
        snap = r['snapshot']
        source_flags = np.asarray(snap.get('domain_flags',np.zeros(len(p),np.uint8)))
        if np.any(source_flags>MODEL):
            raise ValueError('来源含非正式点，禁止作为运算输入。')
        term = dict(source_id=snap['source_id'],mode=MODES[mode],frame_id=snap['frame_id'],
                    direction=frame['basis'][2],frame=frame,unit='mm',path=snap.get('source_path',''),
                    transform=snap.get('transform_pipeline',()),fingerprint=snap['import_info'].get('source_sha256'),
                    quantity_kind='scalar_delta' if scalar(r) else 'absolute_surface')
        if mode:
            z,flags,term['model'] = evaluate_operand(r,p,a,mode,frame,options,check,cancel)
            term['reason'] = '支持域外、掩膜排除或邻域不足'
            term['training_ids'] = snap['point_indices']
            term['support'] = 'matrix' if 'matrix_rc' in snap else 'scatter'
        elif k:
            idx = match_exact(a,p,audit,tolerance=options.get('tolerance',0),check=check)
            term['reason'] = 'XY 未匹配或多解'
            ok = idx>=0
            z = np.zeros(len(a))
            z[ok] = p[idx[ok],2]
            flags = np.full(len(a),INVALID,np.uint8)
            flags[ok] = source_flags[idx[ok]]
            term['source_indices'] = np.where(ok,np.asarray(snap['point_indices'])[idx],-1)
        else:
            flags = source_flags
            term['source_indices'] = snap['point_indices']
        if k:
            result[:,2] += weight*z
        term['flags'] = flags
        term['matrix_shape'] = snap.get('matrix_shape')
        term['matrix_rc'] = snap.get('matrix_rc')
        term['roi'] = snap.get('domain_roi',snap.get('roi'))
        term['calibration'] = snap.get('domain_calibration')
        term['domain_inverse'] = snap.get('domain_inverse')
        term['rejected_ids'] = snap.get('manual_deletion',{}).get('deleted_point_indices')
        term['upstream_ids'] = [t['source_id'] for t in r.get('operation',{}).get('terms',[])]
        term['rigid_sources'] = [s.get('source_id') for s in r.get('rigid_alignment',{}).get('sources',[])]
        terms.append(term)
        np.maximum(combined,flags,out=combined)
    ids = np.flatnonzero(combined<=MODEL)
    if not len(ids) and not options.get('preview'):
        raise ValueError('无共同有效 XY，请检查基准、测点和支持域。')
    meta = dict(terms=terms,matching=audit,overlap=ratios,flags=combined,flag_names=FLAGS,
                direction=frame['basis'][2],source_id=uuid4().hex,settings=options,
                invalid_reason='实测未唯一配对或模型支持域外')
    return result,ids,compensating or sum(weights)==1,meta
