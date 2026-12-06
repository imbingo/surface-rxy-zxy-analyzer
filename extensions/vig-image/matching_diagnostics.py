"""Bounded, aggregate-only local diagnostics for VIG point correspondence."""
from copy import deepcopy
from pathlib import PureWindowsPath
import numpy as np


def xy_summary(x,y,check=lambda: None):
    x,y=np.asarray(x,dtype=float).reshape(-1),np.asarray(y,dtype=float).reshape(-1)
    count=0;low=np.full(2,np.inf);high=np.full(2,-np.inf)
    for start in range(0,len(x),32768):
        check();a,b=x[start:start+32768],y[start:start+32768]
        mask=np.isfinite(a)&np.isfinite(b)
        count+=int(mask.sum())
        if mask.any():
            low=np.minimum(low,[a[mask].min(),b[mask].min()])
            high=np.maximum(high,[a[mask].max(),b[mask].max()])
    return dict(total_points=len(x),finite_xy_points=count,
                x_mm=[float(low[0]),float(high[0])] if count else None,
                y_mm=[float(low[1]),float(high[1])] if count else None)



def _number(value):
    try:
        result=float(value)
        return result if np.isfinite(result) else None
    except (TypeError,ValueError):return None


def _offset(value):
    if not isinstance(value,(list,tuple,np.ndarray)):return None
    try:
        if len(value)!=2:return None
    except TypeError:return None
    return [_number(x) for x in value]


def _bounds(value):
    if not isinstance(value,dict):return None
    return {key:(_offset(value.get(key)) if key in ('x_mm','y_mm') else _number(value.get(key)))
            for key in ('total_points','finite_xy_points','x_mm','y_mm')}


def fixed_summary(value):
    return dict(mode='fixed',value_um=_number(value))


def input_summary(record,check=lambda: None):
    trace=record.get('thickness_input') or {}
    info=record.get('import_info') or {}
    if not isinstance(trace,dict):trace={}
    if not isinstance(info,dict):info={}
    units=info.get('mapped_xyz_units') or {}
    if not isinstance(units,dict):units={}
    name=record.get('source_path') or info.get('source_path') or record.get('name','')
    # Both slash styles are handled; do not include local directory paths.
    summary=dict(name=PureWindowsPath(str(record.get('name',''))).name,
        source_filename=PureWindowsPath(str(name)).name,
        current_xy_mm=xy_summary(record['x'],record['y'],check),
        array_unit='mm',import_units={axis:str(units.get(axis,''))[:32] for axis in 'xyz'},
        source_offset_mm=_offset(trace.get('source_offset_mm')),
        current_offset_fields_mm=[_number(record.get('offset_x',0)),_number(record.get('offset_y',0))],
        matching_mode=trace.get('matching_mode','independent'),
        source_xy_mm=_bounds(trace.get('source_xy_mm')),
        registered_source_xy_mm=_bounds(trace.get('registered_source_xy_mm')),
        coordinate_assignment=trace.get('reference','当前传入坐标'))
    return summary



def _range_text(value):
    if not value:return '未记录'
    def extent(axis):
        pair=value.get(axis)
        if not pair or any(x is None for x in pair):return '无有效坐标'
        return f'{pair[0]:.9g} 至 {pair[1]:.9g}'
    return 'X '+extent('x_mm')+' mm；Y '+extent('y_mm')+' mm'


def _offset_text(value):
    if value is None:return '未记录'
    return str(value)+' mm'


def format_diagnostic(value):
    lines=['VIG / defocus 本地匹配诊断',
        f"实际 XY 匹配容差：{value['tolerance_mm']:.9g} mm（{value['tolerance_mm']*1000:.9g} µm）",
        '匹配方式：'+{'mutual_nearest':'双向最近邻，以两层为 XY 基准','thickness_correspondence':'复用膜厚已确认点组，保持总成坐标'}.get(value.get('matching_mode'),'尚未通过点组校验'),
        '最终共同匹配点数：'+str(value.get('common_points','尚未完成')),
        '说明：'+value.get('conclusion','等待完成匹配')]
    for step in value.get('steps',[]):
        lines.append(step['label']+'：')
        if step['mode']=='saved_correspondence':
            lines.append(f"  复用膜厚已确认点组 {step['accepted_points']} 点；未进行最近邻距离筛选")
        else:
            distances=step['nearest_distance_mm']
            distance_text=('无可用的有限最近邻距离，距离不可计算' if distances is None else
                '最近邻距离 min / median / max：'+ ' / '.join(f'{distances[k]:.9g}' for k in ('min','median','max'))+' mm（'+
                ' / '.join(f'{distances[k]*1000:.9g}' for k in ('min','median','max'))+' µm）')
            lines.extend(['  '+distance_text,
                f"  容差内最近邻 {step['within_tolerance_points']}；双向最近邻保留 {step['accepted_points']}；双向筛选剔除 {step['removed_by_mutual']} 点"])
        lines.append(f"  各层共同有效点：{step['common_before']} → {step['common_after']}")
    lines.extend(['输入范围与配准记录：','输入数组坐标单位：mm；导入单位仅作来源记录，不在此再次换算。',
        '已写入数据槽的当前 XY 直接用于匹配；位移字段不在 VIG 中再次叠加。'])
    for role,item in value.get('inputs',{}).items():
        if item.get('mode')=='fixed':
            lines.append(f"{role}：固定厚度 {item['value_um'] if item['value_um'] is not None else '无效值'} µm，不参与 XY 匹配")
            continue
        shape=item['current_xy_mm']
        lines.extend([f"{dict(two='两层总厚',three='三层总厚',up='UP 厚度',mid='mid 厚度',low='low 厚度').get(role,role)}：{item['name']} / {item['source_filename']}",
            f"  当前点数 {shape['total_points']}；有限 XY {shape['finite_xy_points']}；{_range_text(shape)}",
            '  来源导入单位：'+(' / '.join(a.upper()+' '+u for a,u in item['import_units'].items() if u) or '未记录')+
            '；当前位移字段 '+_offset_text(item['current_offset_fields_mm'])+'；膜厚原位移 '+_offset_text(item['source_offset_mm']),
            f"  膜厚配准前范围（已完成单层处理）：{_range_text(item['source_xy_mm'])}",
            f"  原膜厚配准后范围：{_range_text(item['registered_source_xy_mm'])}",
            f"  当前坐标来源：{item['coordinate_assignment']}"])
    if value.get('result_counts'):lines.append('后续计算点数：'+str(value['result_counts']))
    if value.get('calculation_error'):lines.append('本次错误：'+value['calculation_error'])
    lines.append('摘要只包含范围、数量和统计值，不包含逐点坐标或自动上传行为。')
    return '\n'.join(lines)


class VigMatchingError(ValueError):
    def __init__(self,message,diagnostic):
        self.matching_diagnostic=deepcopy(diagnostic)
        super().__init__(message+'\n\n'+format_diagnostic(diagnostic))
