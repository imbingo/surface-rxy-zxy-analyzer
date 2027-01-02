"""Snapshot GUI selection for the shared analysis core."""
from copy import deepcopy

import numpy as np

from ..analysis_core import AnalysisCore


class AnalysisMixin(AnalysisCore):
    def _current_xyz_selection_record(self, *, allow_height_matrix=False, allow_processed=False, min_points=3):
        if getattr(self,'matrix_panel',None) is not None and self.df_raw is None:
            from ..matrix_panel import NOTICE
            raise ValueError(NOTICE)
        if self._task_thread is not None or self._pending_sigma_reanalysis:
            raise ValueError('请等待主控后台处理结束后再写入。')
        info = self.import_info
        frame = self.df_raw
        if frame is None or not info.get('mapped_point_frame'):
            raise ValueError('请先在主控导入 XYZ 点表并应用列映射。')
        is_height_matrix = allow_height_matrix and bool(info.get('height_matrix'))
        # The generic fitting host consumes the mapped millimetre frame, including
        # calibrated Pixel XY. Raw-only consumers retain their source restrictions.
        if not allow_processed and ((info.get('input_semantics') != 'xyz_physical'
                                     and not is_height_matrix) or info.get('mapped_xyz_derived')):
            raise ValueError('请使用各轴为实际长度的原始 XYZ 点表及原始坐标列。')
        if info.get('sampled') and not is_height_matrix and not allow_processed:
            raise ValueError('当前导入已抽样，可能遗漏侧壁点。请使用完整 XYZ 点表。')
        if self.transform_pipeline and not allow_processed:
            raise ValueError('请在主控撤销姿态变换后重新检查 ROI，使用共同的原始坐标系。')
        if not allow_processed and (self.display_surface_mode != 'raw' or self.cb_filter.currentIndex() != 0):
            raise ValueError('请在主控选择原始 Z 并关闭高度滤波，再检查选区后写入。')
        shapes = [roi for roi in self.roi_shapes if roi.get('enabled', True)] if self.roi_enabled else []
        if not allow_processed and any(roi.get('type') == 'smart_face' or (
                roi.get('view', 'XY') != 'XY' and (
                    roi.get('display_polynomial_model') is not None or
                    roi.get('display_mode') == 'detrended_um'))
               for roi in shapes):
            raise ValueError('请使用原始投影中的矩形 ROI，关闭智能抓面或残差选区。')
        indices = self.active_idx
        if min_points not in (1, 2, 3):
            raise ValueError('不支持的最少测点数。')
        if indices is None or len(indices) < min_points:
            raise ValueError(f'当前有效点少于 {min_points} 个，请调整 ROI 或恢复删点。')
        if not getattr(self, '_point_selection_ready', False):
            raise ValueError('当前点集选择尚未完成，请检查主控分析状态。')

        if not allow_processed and is_height_matrix and info.get('sampled') and (shapes or not self.manual_mask.all()):
            raise ValueError('抽样矩阵的删点或选区不能直接用于全量转换，请恢复全范围后写入。')

        selected = frame.iloc[indices]
        xyz = selected[['X', 'Y', 'Z']].to_numpy(dtype=float, copy=True)
        processed = bool(allow_processed and (self.transform_pipeline or self.cb_filter.currentIndex() != 0))
        if allow_processed:
            tx, ty, tz = self.get_final_transformed_data(frame)
            analysis_z = getattr(self, '_analysis_z_full', None)
            if analysis_z is not None and len(analysis_z) == len(tz):
                tz = np.asarray(analysis_z, dtype=float)
            xyz = np.column_stack((tx[indices], ty[indices], tz[indices]))
        snapshot_info = deepcopy(info)
        snapshot_info['selection_processed'] = processed or bool(shapes) or not self.manual_mask.all()
        if not np.isfinite(xyz).all():
            raise ValueError('有效点集中包含非有限坐标，请检查导入数据。')
        deleted = np.flatnonzero(~self.manual_mask)
        mapping = {}
        if allow_processed:
            # _topology_* can be divided by the sampling stride. Keep the
            # original pixel IDs so skipped rows never become valid neighbours.
            if {'_matrix_row','_matrix_col'}.issubset(selected.columns):
                mapping['matrix_rc'] = selected[['_matrix_row','_matrix_col']].to_numpy(
                    dtype=np.int64,copy=True)
                mapping['matrix_shape'] = [info.get('matrix_rows'),info.get('matrix_cols')]
            elif not info.get('sampled'):
                rc = self._matrix_rc_for_current_data()
                if rc is not None:
                    mapping['matrix_rc'] = np.column_stack([axis[indices] for axis in rc])
            mapping['matrix_required'] = is_height_matrix
            if len(deleted) and 'matrix_rc' not in mapping:
                mapping['domain_deleted_xy'] = np.column_stack((tx[deleted],ty[deleted]))
        return {
            **mapping,
            'xyz': xyz,
            'unit': 'mm',
            'single_recipe': self._slot_single_recipe_snapshot(),
            'source_name': self.current_source_name,
            'source_path': info.get('source_path', ''),
            'frame_id': info['mapped_point_frame'],
            'import_info': snapshot_info,
            'column_mapping': {axis: info.get(f'mapping_{axis}_col', '') for axis in 'xyz'},
            'input_units': dict(info['mapped_xyz_units']),
            'transform_pipeline': deepcopy(self.transform_pipeline) if allow_processed else (),
            'surface_mode': 'raw',
            'filter': {'mode_index': self.cb_filter.currentIndex() if allow_processed else 0, 'removed_count': getattr(self, 'n_filtered', 0)},
            'roi': {'enabled': bool(self.roi_enabled), 'shapes': deepcopy(shapes)},
            'manual_deletion': {
                'operations': deepcopy(self.manual_delete_operations),
                'deleted_point_indices': deleted,
            },
            'point_indices': indices.copy(),
            'reader_index_labels': selected.index.to_numpy(copy=True),
        }
