"""Spatial matching, registration and subtraction for UI and batch analysis."""
from copy import deepcopy

import numpy as np
from scipy.spatial import cKDTree

from .analysis_core import AnalysisCore
from .task_control import TaskCancelled


class GapCore:
    @staticmethod
    def _shifted_xy(rec):
        return (
            np.asarray(rec['x'], dtype=float) + float(rec.get('offset_x', 0.0)),
            np.asarray(rec['y'], dtype=float) + float(rec.get('offset_y', 0.0)),
        )

    @classmethod
    def _registration_diagnostic(cls, stack, base1, base2, tolerance):
        if stack is None:
            return None
        sx = np.asarray(stack['x'], dtype=float)
        sy = np.asarray(stack['y'], dtype=float)
        stack_finite = np.isfinite(sx) & np.isfinite(sy)
        query = np.column_stack([sx, sy])
        layers = {}
        final_valid = stack_finite.copy()
        any_layer = False
        for key, rec in (('base1', base1), ('base2', base2)):
            if rec is None:
                continue
            any_layer = True
            raw_bx = np.asarray(rec['x'], dtype=float)
            raw_by = np.asarray(rec['y'], dtype=float)
            base_finite = np.isfinite(raw_bx) & np.isfinite(raw_by)
            valid = np.zeros(len(sx), dtype=bool)
            dist = np.full(len(sx), np.inf, dtype=float)
            idx = np.full(len(sx), len(raw_bx), dtype=int)
            if np.any(stack_finite) and np.any(base_finite):
                cache_key = (id(rec['x']), id(rec['y']), len(raw_bx))
                cached = rec.get('_gap_xy_tree')
                if cached is None or cached[0] != cache_key:
                    finite_indices = np.flatnonzero(base_finite)
                    tree = cKDTree(np.column_stack([raw_bx[base_finite], raw_by[base_finite]]))
                    rec['_gap_xy_tree'] = (cache_key, finite_indices, tree)
                else:
                    _, finite_indices, tree = cached
                offset = np.array([
                    float(rec.get('offset_x', 0.0)),
                    float(rec.get('offset_y', 0.0)),
                ])
                # Query the fixed source tree in its original coordinate frame;
                # this is equivalent to rebuilding a tree after every drag, but
                # keeps large-point-cloud dragging responsive.
                local_dist, local_idx = tree.query(
                    query[stack_finite] - offset, distance_upper_bound=tolerance)
                mapped_idx = np.full(len(local_idx), len(raw_bx), dtype=int)
                local_valid = local_dist <= tolerance
                mapped_idx[local_valid] = finite_indices[local_idx[local_valid]]
                dist[stack_finite] = local_dist
                idx[stack_finite] = mapped_idx
                valid[stack_finite] = local_valid
            matched_dist = dist[valid]
            layers[key] = {
                'dist': dist, 'idx': idx, 'valid': valid,
                'matched': int(valid.sum()),
                'mean': float(np.mean(matched_dist)) if len(matched_dist) else np.nan,
                'rms': float(np.sqrt(np.mean(matched_dist ** 2))) if len(matched_dist) else np.nan,
                'max': float(np.max(matched_dist)) if len(matched_dist) else np.nan,
            }
            final_valid &= valid
        if not any_layer:
            final_valid[:] = False
        return {
            'layers': layers,
            'final_valid': final_valid,
            'tolerance': float(tolerance),
        }

    @staticmethod
    def _match_report(tag, dist, idx, valid):
        matched_dist = dist[valid]
        if len(matched_dist) == 0:
            return f"[{tag}] 无匹配点"
        mean_um = np.mean(matched_dist) * 1000
        rms_um = np.sqrt(np.mean(matched_dist ** 2)) * 1000
        max_um = np.max(matched_dist) * 1000
        unique_ratio = len(np.unique(idx[valid])) / valid.sum() * 100
        text = (f"[{tag}] 匹配 {int(valid.sum())} / 未匹配 {int((~valid).sum())}\n"
                f"    匹配距离 均值 {mean_um:.2f} µm | RMS {rms_um:.2f} µm | Max {max_um:.2f} µm\n"
                f"    唯一匹配比例 {unique_ratio:.1f}%")
        if unique_ratio < 99.9:
            text += "  存在多对一重复匹配，建议减小容差"
        return text

    @staticmethod
    def _registration_sample(x, y, limit=60000):
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        finite = np.isfinite(x) & np.isfinite(y)
        points = np.column_stack([x[finite], y[finite]])
        if limit is not None and len(points) > limit:
            # Deterministic spatial ordering: file row order is not geometry.
            points = points[np.lexsort((points[:, 1], points[:, 0]))]
            pick = np.linspace(0, len(points) - 1, limit, dtype=int)
            points = points[pick]
        return points

    @classmethod
    def _optimize_translation(cls, stack, moving, tolerance, cancel_event=None):
        """Locally refine current translation using robust moving-to-reference overlap."""
        reference = cls._registration_sample(stack['x'], stack['y'], limit=None)
        moving_full = cls._registration_sample(moving['x'], moving['y'], limit=None)
        moving_xy = cls._registration_sample(moving['x'], moving['y'])
        if len(reference) < 3 or len(moving_xy) < 3:
            raise ValueError("自动匹配至少需要每层 3 个有效 XY 点。")
        tree_ref = cKDTree(reference)
        start = np.array([
            float(moving.get('offset_x', 0.0)),
            float(moving.get('offset_y', 0.0)),
        ])
        max_adjustment = max(float(tolerance) * 3.0, 0.01)
        capture_radius = max_adjustment

        # Establish the overlap from the operator's current coarse alignment.
        # A fixed trim percentage is unsafe when the reference contains holes or
        # only part of the moving layer can physically overlap it: non-overlap
        # points then pull ICP away from the visibly aligned region.  The local
        # capture gate keeps those points out while retaining the existing
        # maximum-adjustment safety boundary.
        start_shifted = moving_full + start
        start_dist, _ = tree_ref.query(start_shifted)
        start_local = np.isfinite(start_dist) & (start_dist <= capture_radius)
        min_local_points = max(3, min(20, int(np.ceil(len(moving_xy) * 0.01))))

        def cancelled():
            return cancel_event is not None and cancel_event.is_set()

        def refine():
            offset = start.copy()
            iterations = 0
            for iterations in range(1, 31):
                if cancelled():
                    raise TaskCancelled()
                shifted = moving_xy + offset
                dist, idx = tree_ref.query(shifted)
                keep = np.isfinite(dist) & (dist <= capture_radius)
                if keep.sum() < min_local_points:
                    break
                residual = reference[idx[keep]] - shifted[keep]
                delta = np.mean(residual, axis=0)
                offset += delta
                if float(np.hypot(*(offset - start))) > max_adjustment:
                    break
                if float(np.hypot(delta[0], delta[1])) < 1e-9:
                    break
            return offset, iterations

        def score(offset):
            shifted = moving_full + offset
            tree_moving = cKDTree(shifted)
            d_ref, _ = tree_moving.query(reference)
            d_mov, _ = tree_ref.query(shifted)
            residuals = np.concatenate([d_ref, d_mov])
            # Score the same local candidates seen at the starting position so
            # points entering/leaving the gate cannot improve the denominator.
            overlap_dist = d_mov[start_local]
            matched_dist = d_mov[d_mov <= tolerance]
            return {
                # Keep the historical full symmetric RMS as a diagnostic only.
                # A stack may cover a much larger footprint than a single layer,
                # so its non-overlapping area must not reject a valid local match.
                'rms': float(np.sqrt(np.mean(residuals ** 2))),
                'overlap_rms': (float(np.sqrt(np.mean(overlap_dist ** 2)))
                                if len(overlap_dist) else np.nan),
                'overlap_mean': (float(np.mean(overlap_dist))
                                 if len(overlap_dist) else np.nan),
                'matched_rms': (float(np.sqrt(np.mean(matched_dist ** 2)))
                                if len(matched_dist) else np.nan),
                'matched': int(len(matched_dist)),
                'moving_points': int(len(d_mov)),
                'local_points': int(len(overlap_dist)),
            }

        start_quality = score(start)
        proposed, iterations = refine()
        adjustment = float(np.hypot(*(proposed - start)))

        def result(accepted, reason, offset, quality):
            return {
                'accepted': bool(accepted),
                'reason': reason,
                'offset_x': float(offset[0]),
                'offset_y': float(offset[1]),
                'proposed_offset_x': float(proposed[0]),
                'proposed_offset_y': float(proposed[1]),
                'rms': quality['rms'],
                'overlap_rms': quality['overlap_rms'],
                'overlap_mean': quality['overlap_mean'],
                'matched_rms': quality['matched_rms'],
                'matched': quality['matched'],
                'moving_points': quality['moving_points'],
                'local_points': quality['local_points'],
                'start_rms': start_quality['rms'],
                'start_overlap_rms': start_quality['overlap_rms'],
                'start_matched': start_quality['matched'],
                'iterations': int(iterations),
                'adjustment': adjustment,
                'max_adjustment': max_adjustment,
                'capture_radius': capture_radius,
                'start_offset_x': float(start[0]),
                'start_offset_y': float(start[1]),
            }

        if start_local.sum() < min_local_points:
            return result(False, 'insufficient_local_overlap', start, start_quality)
        if not np.isfinite(proposed).all() or adjustment > max_adjustment:
            return result(False, 'max_adjustment', start, start_quality)
        proposed_quality = score(proposed)
        overlap_improved = (
            proposed_quality['matched'] >= start_quality['matched']
            and proposed_quality['overlap_rms'] <= start_quality['overlap_rms'] + 1e-12
        )
        if not overlap_improved:
            return result(False, 'overlap_not_improved', start, start_quality)
        return result(True, '', proposed, proposed_quality)

    @classmethod
    def _auto_registration_payload(cls, stack, base1, base2, tolerance, progress, cancel_event):
        progress(8, "正在自动匹配单片 1")
        results = {'base1': cls._optimize_translation(stack, base1, tolerance, cancel_event)}
        if base2 is not None:
            progress(52, "正在自动匹配单片 2")
            results['base2'] = cls._optimize_translation(stack, base2, tolerance, cancel_event)
        if cancel_event.is_set():
            raise TaskCancelled()
        progress(100, "自动匹配完成")
        return results

    @classmethod
    def _compute_gap_payload(cls, stack, base1, base2, tolerance, progress, cancel_event):
        def check_cancel():
            if cancel_event.is_set():
                raise TaskCancelled()

        sx = np.asarray(stack['x'], dtype=float)
        sy = np.asarray(stack['y'], dtype=float)
        sz = np.asarray(stack['z'], dtype=float)
        b1x, b1y = cls._shifted_xy(base1)
        progress(8, "正在建立单片 1 空间索引")
        tree1 = cKDTree(np.column_stack([b1x, b1y]))
        check_cancel()
        progress(30, "正在匹配单片 1")
        dist1, idx1 = tree1.query(np.column_stack([sx, sy]), distance_upper_bound=tolerance)
        valid1 = dist1 <= tolerance
        reports = [cls._match_report("单片1", dist1, idx1, valid1)]
        valid2 = None
        dist2 = None
        idx2 = None

        if base2 is not None:
            b2x, b2y = cls._shifted_xy(base2)
            check_cancel()
            progress(48, "正在建立单片 2 空间索引")
            tree2 = cKDTree(np.column_stack([b2x, b2y]))
            progress(68, "正在匹配单片 2")
            dist2, idx2 = tree2.query(np.column_stack([sx, sy]), distance_upper_bound=tolerance)
            valid2 = dist2 <= tolerance
            reports.append(cls._match_report("单片2", dist2, idx2, valid2))
            valid = valid1 & valid2
            gap_z = sz[valid] - base1['z'][idx1[valid]] - base2['z'][idx2[valid]]
        else:
            b2x = b2y = None
            valid = valid1
            gap_z = sz[valid] - base1['z'][idx1[valid]]
        check_cancel()
        if len(gap_z) < 10:
            raise ValueError("容差范围内配对成功的有效点不足。请先粗对齐/自动匹配，或检查误差窗口。")
        progress(92, "正在整理配对点和膜厚差值")
        gap_name = f"GAP({stack['name']} - {base1['name']}"
        if base2 is not None:
            gap_name += f" - {base2['name']}"
        gap_name += ")"
        details = {
            'stack_z': sz[valid].copy(),
            'base1_index': idx1[valid].copy(),
            'base1_x': b1x[idx1[valid]].copy(),
            'base1_y': b1y[idx1[valid]].copy(),
            'base1_z': np.asarray(base1['z'])[idx1[valid]].copy(),
            'base1_distance': dist1[valid].copy(),
        }
        if base2 is not None:
            details.update({
                'base2_index': idx2[valid].copy(),
                'base2_x': b2x[idx2[valid]].copy(),
                'base2_y': b2y[idx2[valid]].copy(),
                'base2_z': np.asarray(base2['z'])[idx2[valid]].copy(),
                'base2_distance': dist2[valid].copy(),
            })
        from .thickness_correspondence import create
        progress(93, "保存膜厚有效点对应关系")
        paired_records = dict(stack=stack, base1=base1)
        paired_indices = dict(stack=np.flatnonzero(valid), base1=idx1[valid])
        if base2 is not None:
            paired_records['base2'] = base2
            paired_indices['base2'] = idx2[valid]
        correspondence = create(paired_records, paired_indices, tolerance, check_cancel)
        progress(95, "正在拟合膜厚结果并计算指标")
        plane_metrics = AnalysisCore.compute_plane_metrics(sx[valid], sy[valid], gap_z)
        return {
            'x': sx[valid], 'y': sy[valid], 'z': gap_z, 'name': gap_name,
            'matching_xy': {
                'stack': {'x': sx.copy(), 'y': sy.copy()},
                'base1': {'x': b1x.copy(), 'y': b1y.copy()},
                **({} if base2 is None else {'base2': {'x': b2x.copy(), 'y': b2y.copy()}}),
            },
            'input_traces': {key: {field: deepcopy(rec.get(field)) for field in
                ('name', 'pipeline', 'filter', 'single_recipe', 'metric_quality', 'import_info')}
                for key, rec in (('stack', stack), ('base1', base1), ('base2', base2)) if rec is not None},
            'plane_metrics': plane_metrics, 'plane_metric_count': len(gap_z),
            'details': details, 'correspondence': correspondence,
            'reports': reports, 'tolerance': float(tolerance),
            'sampled': any(rec.get('sampled', False) for rec in (stack, base1, base2) if rec),
            'extrema_preserved': all(rec.get('metric_quality', {}).get('extrema_preserved', True)
                                     for rec in (stack, base1, base2) if rec),
            'layers': {
                'stack': {'name': stack['name'], 'n': int(stack.get('n', len(stack['z']))),
                          'offset_x': 0.0, 'offset_y': 0.0,
                          'registration_mode': 'none'},
                'base1': {'name': base1['name'], 'n': int(base1.get('n', len(base1['z']))),
                          'offset_x': float(base1.get('offset_x', 0.0)),
                          'offset_y': float(base1.get('offset_y', 0.0)),
                          'registration_mode': base1.get('registration_mode', 'none')},
                'base2': None if base2 is None else {
                    'name': base2['name'], 'n': int(base2.get('n', len(base2['z']))),
                    'offset_x': float(base2.get('offset_x', 0.0)),
                    'offset_y': float(base2.get('offset_y', 0.0)),
                    'registration_mode': base2.get('registration_mode', 'none')},
            },
            'diagnostic': {
                'layers': {
                    'base1': {'dist': dist1.copy(), 'idx': idx1.copy(), 'valid': valid1.copy()},
                    **({} if valid2 is None else {
                        'base2': {'dist': dist2.copy(), 'idx': idx2.copy(), 'valid': valid2.copy()}}),
                },
                'final_valid': valid.copy(), 'tolerance': float(tolerance),
            },
        }


def calculate_thickness(records, registration, report, cancel_event):
    """Register the job's private records in place, then return result and proposals."""
    mode = registration['mode']
    tolerance = registration['tolerance_mm']
    layers = records['stack'], records['base1'], records.get('base2')
    for role in ('base1', 'base2'):
        if records.get(role) is None:
            continue
        dx, dy = registration['offsets'][role] if mode != 'none' else (0., 0.)
        records[role].update(offset_x=dx, offset_y=dy,
                             registration_mode='manual' if mode != 'none' else 'none')
    proposals = {}
    if mode == 'auto':
        report(65, '按本组新数据重新执行现有自动配准')
        proposals = GapCore._auto_registration_payload(
            *layers, tolerance, lambda v, t: report(65 + int(v * .13), t), cancel_event)
        for role, proposal in proposals.items():
            if not proposal.get('accepted'):
                raise ValueError(f'{role} 自动配准未接受：{proposal.get("reason", "unknown")}')
            records[role].update(offset_x=float(proposal['offset_x']),
                                 offset_y=float(proposal['offset_y']), registration_mode='auto')
    report(78, '调用现有点匹配及膜厚扣减')
    result = GapCore._compute_gap_payload(
        *layers, tolerance, lambda v, t: report(78 + int(v * .10), t), cancel_event)
    return result, proposals
