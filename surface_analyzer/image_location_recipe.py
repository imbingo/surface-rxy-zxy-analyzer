"""Replay optical search rules against the NEW image before committing UI state."""
from copy import deepcopy
import time
import numpy as np
from .optical_overlay import alignment_affine
from .pose_operations import evaluate_pose
from .image_recognition import (native_image,decode_mark,encode_mark,detect_circle,
    solve_marks,detect_region,validate_region_spec,region_point_mask,isolated_recognition)

ALIGN_KEYS=('dx','dy','angle','sx','sy','flip_x','flip_y')


def has_operations(recipe):
    return any(str(a).startswith('MARK2D(') for a in recipe.get('transform_pipeline',[])) or any(r.get('type')=='optical_region' for r in recipe.get('roi',{}).get('shapes',[]))


def validate_config(config):
    if not config:return
    if not isinstance(config,dict) or config.get('version')!=1:raise ValueError('图像定位 Recipe 配置版本无效')
    correction=config.get('alignment',{})
    if set(correction)!=set(ALIGN_KEYS):raise ValueError('图像定位标定配置不完整')
    alignment_affine((0,1,0,1),**correction)


def replay(recipe,overlay,raw_xyz,*,cancel=None,progress=None,timeout=75):
    if not has_operations(recipe):return recipe
    if overlay is None:raise ValueError('图像定位 Recipe 需要当前数据关联光学图；未执行定位，也未沿用旧轮廓或孔心')
    config=recipe.get('image_location');validate_config(config)
    if not config:raise ValueError('图像定位 Recipe 缺少光学标定配置')
    result=deepcopy(recipe);deadline=time.monotonic()+timeout
    correction=alignment_affine(overlay.base_extent,**config['alignment'])
    def stage(v,s):
        from .workers import check_task_control
        check_task_control(cancel,deadline,stage=s)
        if progress:progress(v,s)
    stage(4,'读取当前文件原始光学像素，准备重新定位')
    pipeline=[]
    for action in result.get('transform_pipeline',[]):
        if str(action).startswith('MARK2D('):
            definition=decode_mark(action)
            stage(12,'重新识别双 Mark，不复用上次孔心')
            matrix=evaluate_pose(*raw_xyz,pipeline,return_affine=True)[3]@correction
            updated=isolated_recognition('marks',overlay,matrix,definition,cancel=cancel,progress=stage,timeout=max(.1,deadline-time.monotonic()))
            solution=updated['solution'];reference=definition['solution']['distance_mm']
            n,s=solution['north'],solution['south']
            if abs(solution['distance_mm']-reference)>max(reference*.03,5*max(n['pitch_mm']+s['pitch_mm'])):
                raise ValueError('双 Mark 孔距与 Recipe 相差超过 3% 或 5 像素，请核对孔位与光学标定；未应用旧建系结果')
            action=encode_mark(updated)
        pipeline.append(action)
    result['transform_pipeline']=pipeline
    tx,ty,tz,matrix=evaluate_pose(*raw_xyz,pipeline,return_affine=True)
    matrix=matrix@correction
    regions=[r for r in result.get('roi',{}).get('shapes',[]) if r.get('type')=='optical_region']
    if regions:
        stage(45,f'重新识别 {len(regions)} 个区域；不使用上次轮廓')
        fresh=isolated_recognition('regions',overlay,matrix,[r['recognition'] for r in regions],cancel=cancel,progress=stage,timeout=max(.1,deadline-time.monotonic()))
        for roi,new in zip(regions,fresh):
            reference=roi.get('recognition_summary',{}).get('area_mm2')
            if reference and not .65<=new['recognition_summary']['area_mm2']/reference<=1.5:
                raise ValueError(f"{roi.get('name','ROI')} 识别面积较 Recipe 明显变化，请人工预览后更新；未沿用旧轮廓")
            new['recognition_summary']['valid_height_points']=int(np.count_nonzero(region_point_mask(tx,ty,new,cancel,deadline,stage)&np.isfinite(tz)))
            identity={key:roi[key] for key in ('id','name','enabled') if key in roi}
            roi.clear();roi.update(new);roi.update(identity)
    stage(100,'本次图像定位全部成功，正在应用 Recipe')
    return result
