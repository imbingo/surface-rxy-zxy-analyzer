"""Coordinate the interactive analysis lifecycle, caches and background jobs."""
from copy import deepcopy
import hashlib
import time

import numpy as np

from ..polynomial import fit_polynomial_surface
from .analysis import AnalysisMixin


class AnalysisController(AnalysisMixin):
    @staticmethod
    def _analysis_data_fingerprint(idx, tx, ty, tz):
        """Collision-resistant point-set & value fingerprint (distinguishes any index subset or Z change)."""
        idx_arr = np.ascontiguousarray(idx, dtype=np.int64)
        h = hashlib.blake2b(digest_size=16)
        h.update(idx_arr.tobytes())
        h.update(np.ascontiguousarray(tz[idx_arr], dtype=np.float64).tobytes())
        # Include coordinate summary so XY transforms/edits cannot collide even if Z is unchanged.
        if len(idx_arr):
            step = max(1, len(idx_arr) // 4096)
            h.update(np.ascontiguousarray(tx[idx_arr[::step]], dtype=np.float64).tobytes())
            h.update(np.ascontiguousarray(ty[idx_arr[::step]], dtype=np.float64).tobytes())
        return (int(len(idx_arr)), h.digest())

    def _build_sigma_cache_key(self, idx, tx, ty, tz, sigma_k, sigma_iter, sigma_order, detrend_order):
        return (
            'sigma-v2',
            int(self._df_version),
            self._analysis_data_fingerprint(idx, tx, ty, tz),
            tuple(self.transform_pipeline),
            repr(self.roi_shapes) if self.roi_enabled else '',
            float(sigma_k),
            int(sigma_iter),
            str(sigma_order),
            int(detrend_order),
        )

    def _build_local_median_cache_key(self, idx, tx, ty, tz, neighbor_k, threshold_mm):
        return (
            'local-median-v1',
            int(self._df_version),
            self._analysis_data_fingerprint(idx, tx, ty, tz),
            tuple(self.transform_pipeline),
            repr(self.roi_shapes) if self.roi_enabled else '',
            int(neighbor_k),
            float(threshold_mm),
        )

    def _build_spatial_cache_key(self, active_idx, tx, ty, tz, gaussian_sigma):
        return (
            'spatial-v2',
            int(self._df_version),
            self._analysis_data_fingerprint(active_idx, tx, ty, tz),
            tuple(self.transform_pipeline),
            repr(self.roi_shapes) if self.roi_enabled else '',
            float(gaussian_sigma),
        )

    def _schedule_analysis_background_task(self, name, work, accept, *, on_error=None,
                                           timeout_s=None, wait_message=None):
        """Launch or coalesce a background analysis task without piling up queues."""
        if self._task_thread is not None:
            self._pending_sigma_reanalysis = True
            self._import_mapping_ready = True
            if self._task_kind in ('analysis', 'roi_rebuild'):
                # Supersede outdated analysis task instead of blocking or queuing duplicates.
                self._cancel_background_task()
            self._show_status(wait_message or f"数据已更新，正在等待后台执行{name}。")
            return False
        return self._run_background_task(
            name, work, accept,
            on_error=on_error or (lambda message: self._show_status(f"{name}失败：{message}", 12000)),
            timeout_s=timeout_s,
            task_kind='analysis')

    def set_xy_filtered_display_mode(self, mode):
        mode = mode if mode in ('dimmed', 'hide', 'raw') else 'dimmed'
        if mode == getattr(self, 'xy_filtered_display_mode', 'dimmed'):
            self._sync_xy_filtered_toggle_button()
            return
        self.xy_filtered_display_mode = mode
        if hasattr(self, 'cb_color_scale'):
            self.cb_color_scale.set_filtered_display_mode(mode, emit=False)
        self._sync_xy_filtered_toggle_button()
        self.update_plots_only(preserve_view=True)

    def _cycle_xy_filtered_display_mode(self):
        order = ('dimmed', 'hide', 'raw')
        cur = getattr(self, 'xy_filtered_display_mode', 'dimmed')
        nxt = order[(order.index(cur) + 1) % len(order)] if cur in order else 'dimmed'
        self.set_xy_filtered_display_mode(nxt)

    def _sync_xy_filtered_toggle_button(self):
        btn = getattr(getattr(self, 'canvas', None), 'btn_xy_filtered_toggle', None)
        if btn is None:
            return
        n_filt = int(getattr(self, 'n_filtered', 0) or 0)
        if n_filt <= 0:
            btn.hide()
            return
        mode = getattr(self, 'xy_filtered_display_mode', 'dimmed')
        labels = {
            'dimmed': f'剔除点: 灰显 ({n_filt:,})',
            'hide': f'剔除点: 隐藏 ({n_filt:,})',
            'raw': f'剔除点: 原样 ({n_filt:,})',
        }
        btn.setText(labels.get(mode, labels['dimmed']))
        btn.show()

    def update_analysis(self):
        self._point_selection_ready = False
        if self.df_raw is None: return
        self._history_sync()
        if hasattr(self, 'adjustment_panel'):
            self._parallel_revision = int(getattr(self, '_parallel_revision', 0) or 0) + 1
            self.parallel_result = None
            self.adjustment_panel.invalidate('主控处理或 ROI 已更新；面槽保留设置时快照，请重新设置对应面并计算平行度。')
            self._update_parallel_result_ui()
        total_started = time.perf_counter()
        try:
            tx, ty, tz = self.get_final_transformed_data(self.df_raw)
            self._update_pipeline_label()
            matrix_rc = self._matrix_rc_for_current_data()
            roi_mask_all = None

            manual_deleted = int((~self.manual_mask).sum())
            idx = np.where(self.manual_mask)[0]
            self.last_roi_keep_count = None
            if len(idx) < 3 and not self._roi_is_active():
                self._analysis_revision += 1
                self.active_idx = idx
                self._point_selection_ready = bool(len(idx))
                self._analysis_z_full = np.asarray(tz, dtype=float).copy()
                self.n_filtered = 0
                self.last_metrics = None
                self.current_coeffs = None
                self.high_order_models = {}
                self._clear_result_labels()
                self._show_status("有效点少于 3 个，未拟合平面；可写入拓展模块作为点特征。", 10000)
                self.draw_plots(tx, ty, tz, roi_mask_all=roi_mask_all)
                self.setup_selectors()
                return

            if self._roi_is_active():
                mask_started = time.perf_counter()
                roi_hit, roi_key, cached_roi_mask = self._lookup_effective_roi_mask_cached(
                    tx, ty, tz, matrix_rc=matrix_rc)
                has_smart_roi = any(
                    r.get('enabled', True) and r.get('type') == 'smart_face'
                    for r in (self.roi_shapes or [])
                )
                async_roi_threshold = 100_000 if has_smart_roi else 250_000
                if not roi_hit and self.isVisible() and len(tx) > async_roi_threshold:
                    self.last_metrics = None
                    self._clear_result_labels()
                    snap_tx = np.asarray(tx, dtype=float).copy()
                    snap_ty = np.asarray(ty, dtype=float).copy()
                    snap_tz = np.asarray(tz, dtype=float).copy()
                    snap_matrix = (
                        (np.asarray(matrix_rc[0]).copy(), np.asarray(matrix_rc[1]).copy())
                        if matrix_rc is not None else None
                    )
                    snap_shapes = deepcopy(self.roi_shapes)
                    snap_manual = (np.asarray(self.manual_mask, dtype=bool).copy()
                                   if self.manual_mask is not None else None)
                    expected_roi_key = roi_key

                    def roi_work(progress, cancel_event):
                        keep_mask = self._roi_keep_mask_for_arrays(
                            snap_tx, snap_ty, snap_tz, snap_shapes, True,
                            matrix_rc=snap_matrix, topology_domain_mask=snap_manual,
                            cancel_event=cancel_event, progress=progress, background=True)
                        return expected_roi_key, keep_mask

                    def roi_accept(payload):
                        done_key, keep_mask = payload
                        if self.df_raw is None:
                            return
                        cur_tx, cur_ty, cur_tz = self.get_final_transformed_data(self.df_raw)
                        cur_matrix = self._matrix_rc_for_current_data()
                        _, cur_key, _ = self._lookup_effective_roi_mask_cached(
                            cur_tx, cur_ty, cur_tz, matrix_rc=cur_matrix)
                        if cur_key != done_key:
                            # Input changed while rebuilding ROI: discard stale result and recompute latest.
                            self._pending_sigma_reanalysis = True
                            return
                        self._store_effective_roi_mask_cached(done_key, keep_mask)
                        self.update_analysis()

                    self._schedule_analysis_background_task(
                        "重建 ROI 掩码", roi_work, roi_accept,
                        wait_message="数据或 ROI 已变化，正在等待后台重建 ROI 掩码。")
                    return

                roi_mask_all = (cached_roi_mask if roi_hit else
                                self._get_effective_roi_mask_cached(tx, ty, tz, matrix_rc=matrix_rc))
                mask_seconds = time.perf_counter() - mask_started
                idx = idx[roi_mask_all[idx]]
                self.last_roi_keep_count = int(len(idx))
                if len(idx) < 3:
                    self._analysis_revision += 1
                    self.active_idx = idx
                    self._point_selection_ready = bool(len(idx))
                    self._analysis_z_full = np.asarray(tz, dtype=float).copy()
                    self.n_filtered = 0
                    self.last_metrics = None
                    self.current_coeffs = None
                    self.high_order_models = {}
                    self._clear_result_labels()
                    self.lbl_filter_info.setText(
                        f"滤波剔除: 0 点 | 手动删除: {manual_deleted} 点 | ROI保留: {len(idx)} 点 | 参与拟合: {len(idx)} 点")
                    self._refresh_roi_ui(update=False, effective_roi_mask=roi_mask_all)
                    self._show_status("ROI 内有效点少于 3 个，未拟合平面；可写入拓展模块作为点特征。", 10000)
                    self.draw_plots(tx, ty, tz, roi_mask_all=roi_mask_all)
                    self.setup_selectors()
                    return

            else:
                mask_seconds = 0.0
            analysis_started = time.perf_counter()
            xb, yb, zb = tx[idx], ty[idx], tz[idx]

            # 1. 滤波（主界面与批量共用同一分发 filter_keep_mask）
            self._import_ui_stage(95, '正在按当前参数执行异常点滤波')
            mode = self.cb_filter.currentIndex()
            self.n_filtered = 0
            sigma_order = str(self.cb_sigma_residual.currentData() or 'order1')
            sigma_k_value = float(self.spin_sigma.value())
            sigma_iter_value = int(self.spin_sigma_iter.value())
            neighbor_k_value = int(self.spin_k.value())
            threshold_value = float(self.spin_thresh.value()) * 1e-3
            detrend_order_value = self._current_detrend_order()

            # Mode 2: 局部中位数滤波（大数据走后台分块计算，不阻塞 UI）
            local_median_key = (
                self._build_local_median_cache_key(
                    idx, tx, ty, tz, neighbor_k_value, threshold_value)
                if mode == 2 else None
            )
            local_median_cached = getattr(self, '_local_median_async_result', None)
            if mode == 2 and self.isVisible() and len(idx) > 100_000 and (
                    local_median_cached is None or local_median_cached[0] != local_median_key):
                self.last_metrics = None
                self._clear_result_labels()
                snap_xb, snap_yb, snap_zb = xb.copy(), yb.copy(), zb.copy()
                expected_lm_key = local_median_key

                def local_median_work(progress, cancel_event):
                    result = self.filter_keep_mask(
                        snap_xb, snap_yb, snap_zb, 2,
                        k=neighbor_k_value,
                        threshold_mm=threshold_value,
                        cancel_event=cancel_event,
                        progress=progress,
                        return_summary=True)
                    return expected_lm_key, result

                def local_median_accept(payload):
                    key, result = payload
                    if self.df_raw is None or self.cb_filter.currentIndex() != 2:
                        return
                    cur_tx, cur_ty, cur_tz = self.get_final_transformed_data(self.df_raw)
                    cur_idx = np.where(self.manual_mask)[0]
                    if self._roi_is_active():
                        cur_hit, _, cur_roi = self._lookup_effective_roi_mask_cached(
                            cur_tx, cur_ty, cur_tz, matrix_rc=self._matrix_rc_for_current_data())
                        if not cur_hit:
                            self._pending_sigma_reanalysis = True
                            return
                        cur_idx = cur_idx[cur_roi[cur_idx]]
                    cur_key = self._build_local_median_cache_key(
                        cur_idx, cur_tx, cur_ty, cur_tz,
                        int(self.spin_k.value()), float(self.spin_thresh.value()) * 1e-3)
                    if cur_key != key:
                        self._pending_sigma_reanalysis = True
                        return
                    self._local_median_async_result = (key, result)
                    self.update_analysis()

                self._schedule_analysis_background_task(
                    "局部中位数滤波", local_median_work, local_median_accept,
                    wait_message="数据已载入，正在等待后台执行局部中位数滤波。")
                return

            # Mode 3: 迭代σ裁剪（使用可靠指纹缓存键 + 接受时二次核对版本）
            sigma_key = (
                self._build_sigma_cache_key(
                    idx, tx, ty, tz,
                    sigma_k_value, sigma_iter_value, sigma_order, detrend_order_value)
                if mode == 3 else None
            )
            async_result = self._sigma_async_result
            if mode == 3 and self.isVisible() and len(idx) > 250_000 and (
                    async_result is None or async_result[0] != sigma_key):
                self.last_metrics = None
                self._clear_result_labels()
                snap_xb, snap_yb, snap_zb = xb.copy(), yb.copy(), zb.copy()
                expected_sigma_key = sigma_key

                def sigma_work(progress, cancel_event):
                    progress(5, f"正在后台拟合σ残差模型（{len(snap_zb):,} 点）")
                    result = self.filter_keep_mask(
                        snap_xb, snap_yb, snap_zb, mode, k=neighbor_k_value,
                        threshold_mm=threshold_value,
                        sigma_k=sigma_k_value,
                        sigma_iters=sigma_iter_value,
                        sigma_residual_order=sigma_order,
                        detrend_order=detrend_order_value,
                        cancel_event=cancel_event, return_summary=True)
                    progress(100, "高阶σ残差筛选完成")
                    return expected_sigma_key, result

                def sigma_accept(payload):
                    key, result = payload
                    if self.df_raw is None or self.cb_filter.currentIndex() != 3:
                        return
                    cur_tx, cur_ty, cur_tz = self.get_final_transformed_data(self.df_raw)
                    cur_idx = np.where(self.manual_mask)[0]
                    if self._roi_is_active():
                        cur_hit, _, cur_roi = self._lookup_effective_roi_mask_cached(
                            cur_tx, cur_ty, cur_tz, matrix_rc=self._matrix_rc_for_current_data())
                        if not cur_hit:
                            self._pending_sigma_reanalysis = True
                            return
                        cur_idx = cur_idx[cur_roi[cur_idx]]
                    cur_key = self._build_sigma_cache_key(
                        cur_idx, cur_tx, cur_ty, cur_tz,
                        float(self.spin_sigma.value()),
                        int(self.spin_sigma_iter.value()),
                        str(self.cb_sigma_residual.currentData() or 'order1'),
                        self._current_detrend_order())
                    if cur_key != key:
                        # Discard stale sigma result that no longer matches current data/mask/params.
                        self._pending_sigma_reanalysis = True
                        return
                    self._sigma_async_result = (key, result)
                    self.update_analysis()

                self._schedule_analysis_background_task(
                    "迭代σ裁剪", sigma_work, sigma_accept,
                    wait_message="数据已载入，正在等待后台执行高阶σ残差筛选。")
                return

            if mode == 2 and local_median_cached is not None and local_median_cached[0] == local_median_key:
                keep, sigma_summary = local_median_cached[1]
            elif mode == 3 and async_result is not None and async_result[0] == sigma_key:
                keep, sigma_summary = async_result[1]
            else:
                keep, sigma_summary = self.filter_keep_mask(
                    xb, yb, zb, mode,
                    k=neighbor_k_value,
                    threshold_mm=threshold_value,
                    sigma_k=sigma_k_value,
                    sigma_iters=sigma_iter_value,
                    sigma_residual_order=sigma_order,
                    detrend_order=detrend_order_value, return_summary=True)
                if mode == 2 and local_median_key is not None:
                    self._local_median_async_result = (local_median_key, (keep, sigma_summary))
                elif mode == 3 and sigma_key is not None:
                    self._sigma_async_result = (sigma_key, (keep, sigma_summary))
            self.last_sigma_summary = sigma_summary
            if sigma_summary is None:
                self.import_info.pop('sigma_clip', None)
            else:
                self.import_info['sigma_clip'] = dict(sigma_summary)
            if mode != 0 and keep.sum() < 3:
                self._show_status("滤波后点数不足 3 个，已自动退回未滤波状态。请调整参数。", 10000)
                self.active_idx = idx
            else:
                self.active_idx = idx[keep]
                self.n_filtered = int(len(idx) - keep.sum())

            fx, fy = tx[self.active_idx], ty[self.active_idx]
            fz = tz[self.active_idx]
            self.last_spatial_filter_summary = None
            self.import_info.pop('spatial_gaussian', None)
            analysis_tz = tz
            if mode == 4:
                gaussian_sigma_value = float(self.spin_gaussian_sigma.value())
                active_matrix_rc = None
                if matrix_rc is not None:
                    active_matrix_rc = (
                        np.asarray(matrix_rc[0])[self.active_idx],
                        np.asarray(matrix_rc[1])[self.active_idx])
                spatial_key = self._build_spatial_cache_key(
                    self.active_idx, tx, ty, tz, gaussian_sigma_value)
                cached_spatial = self._spatial_async_result
                if (self.isVisible() and len(self.active_idx) > 250_000 and
                        (cached_spatial is None or cached_spatial[0] != spatial_key)):
                    self.last_metrics = None
                    self._clear_result_labels()
                    snap_fx, snap_fy, snap_fz = fx.copy(), fy.copy(), fz.copy()
                    snap_active_matrix = (
                        (active_matrix_rc[0].copy(), active_matrix_rc[1].copy())
                        if active_matrix_rc is not None else None
                    )
                    expected_spatial_key = spatial_key

                    def gaussian_work(progress, cancel_event):
                        progress(5, f"正在后台构建空间高斯邻域（{len(snap_fz):,} 点）")
                        result = self.spatial_gaussian_filter(
                            snap_fx, snap_fy, snap_fz,
                            sigma_mm=gaussian_sigma_value,
                            matrix_rc=snap_active_matrix,
                            cancel_event=cancel_event, return_summary=True)
                        progress(100, "空间高斯低通完成")
                        return expected_spatial_key, result

                    def gaussian_accept(payload):
                        key, result = payload
                        if self.df_raw is None or self.cb_filter.currentIndex() != 4:
                            return
                        cur_tx, cur_ty, cur_tz = self.get_final_transformed_data(self.df_raw)
                        cur_idx = np.where(self.manual_mask)[0]
                        if self._roi_is_active():
                            cur_hit, _, cur_roi = self._lookup_effective_roi_mask_cached(
                                cur_tx, cur_ty, cur_tz, matrix_rc=self._matrix_rc_for_current_data())
                            if not cur_hit:
                                self._pending_sigma_reanalysis = True
                                return
                            cur_idx = cur_idx[cur_roi[cur_idx]]
                        cur_key = self._build_spatial_cache_key(
                            cur_idx, cur_tx, cur_ty, cur_tz, float(self.spin_gaussian_sigma.value()))
                        if cur_key != key:
                            self._pending_sigma_reanalysis = True
                            return
                        self._spatial_async_result = (key, result)
                        self.update_analysis()

                    self._schedule_analysis_background_task(
                        "空间高斯低通", gaussian_work, gaussian_accept,
                        wait_message="数据已载入，正在等待后台执行空间高斯低通。")
                    return
                if cached_spatial is not None and cached_spatial[0] == spatial_key:
                    fz, spatial_summary = cached_spatial[1]
                else:
                    fz, spatial_summary = self.spatial_gaussian_filter(
                        fx, fy, fz,
                        sigma_mm=gaussian_sigma_value,
                        matrix_rc=active_matrix_rc, return_summary=True)
                    self._spatial_async_result = (spatial_key, (fz, spatial_summary))
                analysis_tz = tz.copy()
                analysis_tz[self.active_idx] = fz
                self.last_spatial_filter_summary = spatial_summary
                self.import_info['spatial_gaussian'] = dict(spatial_summary)
            self._analysis_z_full = analysis_tz

            info_parts = [f"滤波剔除: {self.n_filtered} 点", f"手动删除: {manual_deleted} 点"]
            if self._roi_is_active():
                info_parts.append(f"ROI保留: {self.last_roi_keep_count} 点")
            info_parts.append(f"参与拟合: {len(self.active_idx)} 点")
            if sigma_summary is not None:
                info_parts.append(
                    f"σ残差: {sigma_summary['actual_order']}阶 | 实际迭代: "
                    f"{sigma_summary['actual_iterations']}")
            if self.last_spatial_filter_summary is not None:
                info_parts.append(
                    f"高斯σ={self.last_spatial_filter_summary['sigma_mm']:.4g} mm | "
                    f"Z变化RMS={self.last_spatial_filter_summary['rms_change_um']:.3f} µm")
            self.lbl_filter_info.setText(" | ".join(info_parts))
            if sigma_summary and sigma_summary.get('fallback_reason'):
                self._show_status(
                    f"σ残差模型已从请求的{sigma_summary['requested_order']}阶降为"
                    f"{sigma_summary['actual_order']}阶：{sigma_summary['fallback_reason']}", 15000)

            self.import_info['final_effective_rows'] = int(len(self.active_idx))
            self.import_info['analysis_rows'] = int(len(self.df_raw))

            # 2. 最终拟合与指标（与批量处理共用 compute_plane_metrics）
            self._import_ui_stage(96, '正在计算平面、PV、Rx/Ry 和高阶残差')
            try:
                m = self.compute_plane_metrics(fx, fy, fz)
            except ValueError as exc:
                # The XYZ selection is still usable when Z(X,Y) has no fit.
                self.last_metrics = None
                self.current_coeffs = None
                self.high_order_models = {}
                self._high_order_inputs = None
                self._analysis_revision += 1
                self._clear_result_labels()
                self.lbl_eqn.setText("高度面拟合不可用")
                self.lbl_eqn.setToolTip(str(exc))
                for label in (self.lbl_z, self.lbl_pv, self.lbl_ttv, self.lbl_rx, self.lbl_ry, self.lbl_rms, self.lbl_p97, self.lbl_std3):
                    label.setText("不可用")
                    label.setToolTip(str(exc))
                self._update_surface_display_metrics()
                self.draw_plots(tx, ty, analysis_tz, roi_mask_all=roi_mask_all)
                self.setup_selectors()
                self._refresh_roi_ui(update=False, effective_roi_mask=roi_mask_all)
                self._point_selection_ready = True
                self._show_status(f"高度面拟合不可用：{exc}", 10000)
                return
            c = m['coeffs']
            self.current_coeffs = c
            mean_z, ttv, pv, rx, ry = m['mean_z'], m['ttv'], m['pv'], m['rx'], m['ry']

            self._analysis_revision += 1
            self._high_order_inputs = (fx, fy, fz)
            self.high_order_models = {}
            requested_order = 1
            if self.display_surface_mode != 'raw':
                try:
                    requested_order = int(self.display_surface_mode.rsplit('_', 1)[1])
                except (ValueError, IndexError):
                    requested_order = 1
            for order in sorted({1, requested_order}):
                try:
                    self.high_order_models[order] = fit_polynomial_surface(fx, fy, fz, order)
                except ValueError:
                    # Small or degenerate ROIs can make higher orders unavailable while
                    # the authoritative plane result remains valid.
                    continue

            self.last_metrics = {'a': m['a'], 'b': m['b'], 'c': m['c'],
                                  'mean_z': mean_z, 'rms': m['rms'], 'std3': m['std3'],
                                  'pv': pv, 'ttv': ttv,
                                  'rx': rx, 'ry': ry,
                                  'estimated': self._current_metric_quality()['estimated'],
                                  'quality_label': self._current_metric_quality()['label']}
            self.last_metrics['high_order'] = {
                order: {
                    'residual_pv_um': model['residual_pv_um'],
                    'residual_rms_um': model['residual_rms_um'],
                    'fit_pv_um': model['fit_pv_um'],
                    'r_squared': model['r_squared'],
                    'condition': model['condition'],
                }
                for order, model in self.high_order_models.items()
            }

            # UI 更新
            quality = self._current_metric_quality()
            approx = "≈" if quality['estimated'] else ""
            relation = "≈" if quality['estimated'] else "="
            self.lbl_eqn.setText(f"Z {relation} {c[0]:.4f}·X + {c[1]:.4f}·Y + {c[2]:.4f}")
            # 单位已在结果卡片标题中展示，这里只写数值，避免重复
            self.lbl_z.setText(f"{approx}{mean_z:.5f}")
            self.lbl_pv.setText(f"{approx}{pv:.3f}"); self.lbl_ttv.setText(f"{approx}{ttv:.3f}")
            self.lbl_rx.setText(f"{approx}{rx:.2f}"); self.lbl_ry.setText(f"{approx}{ry:.2f}")
            self._refresh_judgment('single')
            self._update_surface_display_metrics()
            if quality['estimated']:
                self._show_status(f"{quality['label']}：{quality['warning']}", 12000)
            analysis_seconds = time.perf_counter() - analysis_started
            plot_started = time.perf_counter()
            self._import_ui_stage(99, '正在准备四视图与显示数据')
            self.draw_plots(tx, ty, analysis_tz, roi_mask_all=roi_mask_all)
            plot_seconds = time.perf_counter() - plot_started
            self.setup_selectors()
            self._refresh_roi_ui(update=False, effective_roi_mask=roi_mask_all)
            self._point_selection_ready = True
            self.smart_roi_performance.update({
                'mask_combine_seconds': float(mask_seconds),
                'analysis_seconds': float(analysis_seconds),
                'plot_seconds': float(plot_seconds),
                'total_seconds': float(time.perf_counter() - total_started),
            })
            if hasattr(self, 'lbl_roi_info'):
                perf = self.smart_roi_performance
                self.lbl_roi_info.setToolTip(
                    f"拓扑 {perf.get('topology_seconds', 0.0):.3f}s "
                    f"({perf.get('topology_cache', '--')}) | 抓面 {perf.get('grow_seconds', 0.0):.3f}s | "
                    f"Mask {perf.get('mask_combine_seconds', 0.0):.4f}s | "
                    f"分析 {perf.get('analysis_seconds', 0.0):.3f}s | "
                    f"绘图 {perf.get('plot_seconds', 0.0):.3f}s | 总计 {perf.get('total_seconds', 0.0):.3f}s\n"
                    f"Topology input {perf.get('topology_input_count', perf.get('points', 0)):,} | "
                    f"Candidate {perf.get('candidate_after_residual', perf.get('candidate_input_count', 0)):,} | "
                    f"Connected {perf.get('connected_result_count', perf.get('selected', 0)):,}\n"
                    f"Fast {perf.get('fast_accept', 0):,} | Reject {perf.get('fast_reject', 0):,} | "
                    f"Slow {perf.get('slow_path', 0):,} | 局部拟合 {perf.get('local_plane_fits', 0):,}")
        except Exception as e:
            self.last_metrics = None
            self.current_coeffs = None
            self.high_order_models = {}
            self._clear_result_labels()
            self._update_surface_display_metrics()
            self._show_status(f"分析无效: {e}", 10000)
        finally:
            # Smart ROI analysis can fill diagnostic/spacing metadata. Keep it
            # in the current snapshot without treating it as another user edit.
            self._history_sync(record=False)
