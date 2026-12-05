"""Verified row correspondences shared by thickness and downstream calculations."""
import hashlib
import json
from pathlib import Path
import numpy as np


STALE = '膜厚点对应关系已失效，请重新计算三层膜厚后再复用。'


def record_signature(record, check_cancel=lambda: None):
    """Hash actual owned arrays and processing provenance, in cancellable blocks."""
    digest = hashlib.sha256()
    def update(value):
        if isinstance(value,np.generic):value=value.item()
        if isinstance(value,float) and not np.isfinite(value):value=None
        if isinstance(value,Path):value=str(value)
        check_cancel()
        if isinstance(value, np.ndarray):
            digest.update(str((value.shape, str(value.dtype))).encode())
            if value.dtype.hasobject:
                update(value.tolist())
            else:
                flat=value.reshape(-1)
                for start in range(0, len(flat), 32768):
                    check_cancel()
                    digest.update(np.ascontiguousarray(flat[start:start+32768]).tobytes())
        elif isinstance(value, dict):
            for key in sorted(value,key=str):
                digest.update(str(key).encode('utf-8'));update(value[key])
        elif isinstance(value, (list,tuple)):
            digest.update(b'[')
            for v in value:update(v)
            digest.update(b']')
        else:
            digest.update((type(value).__name__+':'+str(value)+';').encode('utf-8'))
    for axis in 'xyz':
        array=np.asarray(record[axis], dtype='<f8').reshape(-1)
        update(array)
    update({key:record.get(key) for key in ('name','source_path','offset_x','offset_y',
        'registration_mode','pipeline','filter','roi','single_recipe','import_info')})
    return digest.hexdigest()


def create(records, indices, tolerance, check_cancel=lambda: None):
    signatures={role:record_signature(record,check_cancel) for role,record in records.items()}
    rows={role:np.asarray(index,dtype=np.int64).copy() for role,index in indices.items()}
    identity=_identity(signatures,rows,tolerance)
    return dict(schema_version=1, id=identity,reference='stack',
                tolerance_mm=float(tolerance),signatures=signatures,indices=rows,
                input_counts={role:len(record['z']) for role,record in records.items()},
                matched_count=len(rows['stack']))



def _identity(signatures, rows, tolerance):
    digest=hashlib.sha256(json.dumps(signatures,sort_keys=True).encode())
    for role,index in sorted(rows.items()):digest.update(role.encode());digest.update(index.astype('<i8').tobytes())
    digest.update(repr(float(tolerance)).encode())
    return digest.hexdigest()


def validate(records, correspondence, check_cancel=lambda: None, progress=lambda value,text: None):
    if not isinstance(correspondence,dict) or correspondence.get('schema_version')!=1:
        raise ValueError('缺少膜厚成功计算的点对应关系，请先重新计算三层膜厚。')
    if set(records)!={'stack','base1','base2'}:
        raise ValueError('复用需要三层膜厚的堆叠总成、单片 1、单片 2。')
    indices=correspondence.get('indices',{})
    n=correspondence.get('matched_count',0)
    if not isinstance(n,(int,np.integer)) or n<1 or set(indices)!=set(records):raise ValueError(STALE)
    rows={};signatures={}
    labels={'stack':'总成','base1':'两层','base2':'UP'}
    for i,(role,record) in enumerate(records.items()):
        progress(5+i*15,'校验膜厚 '+labels[role]+' 输入与处理参数')
        raw=np.asarray(indices[role])
        if raw.ndim!=1 or len(raw)!=n or not np.issubdtype(raw.dtype,np.integer):raise ValueError(STALE)
        if np.any(raw<0) or np.any(raw>=len(record['z'])):raise ValueError(STALE)
        signatures[role]=record_signature(record,check_cancel)
        if signatures[role]!=correspondence.get('signatures',{}).get(role):raise ValueError(STALE)
        rows[role]=raw.astype(np.int64,copy=False)
    if len(np.unique(rows['stack']))!=n:raise ValueError(STALE)
    expected=_identity(signatures,rows,correspondence['tolerance_mm'])
    if expected!=correspondence.get('id'):raise ValueError(STALE)
    return rows
