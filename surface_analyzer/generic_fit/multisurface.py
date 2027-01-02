"""Bounded previews of measured surfaces in the active measurement frame."""
from concurrent.futures import ThreadPoolExecutor, CancelledError
from threading import Event
from PyQt6.QtCore import QTimer, Qt, QSignalBlocker
from PyQt6.QtWidgets import QDialog, QPushButton, QComboBox
import numpy as np
from matplotlib import colormaps, ticker
from surface_analyzer.color_scale_widget import ColorScaleButton
from surface_analyzer.plotting import resolve_color_limits
from matplotlib.colors import Normalize
from matplotlib.figure import Figure
from matplotlib.cm import ScalarMappable
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from PyQt6.QtWidgets import QWidget, QLabel, QHBoxLayout, QVBoxLayout


def prepare(xyz, check=lambda: None):
    """Run in the feature worker. Keep one real point per occupied display cell."""
    if len(xyz) < 3:
        return None
    center = xyz.mean(axis=0, dtype=float)
    low, high = xyz.min(axis=0), xyz.max(axis=0)
    span = high[:2] - low[:2]
    if not np.isfinite(center).all() or min(span) <= 0:
        return None

    def blocks():
        for start in range(0, len(xyz), 65536):
            check()
            yield xyz[start:start+65536]

    cov = np.zeros((3, 3))
    for pts in blocks():
        d = pts - center
        cov += d.T @ d
    slope, _, rank, _ = np.linalg.lstsq(cov[:2, :2], cov[:2, 2], rcond=1e-12)
    if rank < 2:
        return None
    shape = np.maximum(2, np.rint(50 * span / span.max()).astype(int))
    grid = np.full((*shape, 4), np.nan)
    best = np.full(tuple(shape), np.inf)
    lo, hi = np.inf, -np.inf
    for pts in blocks():
        res = pts[:, 2] - center[2] - (pts[:, :2] - center[:2]) @ slope
        lo, hi = min(lo, res.min()), max(hi, res.max())
        pos = (pts[:, :2] - low[:2]) / span * (shape - 1)
        ix = np.rint(pos).astype(int)
        dist = ((pos - ix)**2).sum(axis=1)
        ij = tuple(ix.T)
        prev = best[ij]
        np.minimum.at(best, ij, dist)
        keep = (dist < prev) & (dist == best[ij])
        grid[tuple(ix[keep].T)] = np.column_stack((pts[keep], res[keep]))
    # Project the written XYZ cloud independently of the coarse 3D mesh.
    # Bound interactive redraws for large scans, preserving both profiles'
    # Z and residual envelopes in each horizontal bin.
    if len(xyz) <= 60000:
        preview = xyz
    else:
        indices = [np.linspace(0, len(xyz)-1, 40000, dtype=int)]
        extrema = np.full((2, 2, 2, 512), -np.inf)
        picks = np.full(extrema.shape, -1, dtype=int)
        start = 0
        for pts in blocks():
            residual = pts[:, 2]-center[2]-(pts[:, :2]-center[:2]) @ slope
            for axis in (0, 1):
                bins = np.clip(((pts[:, axis]-low[axis])/span[axis]*512).astype(int), 0, 511)
                for k, values in enumerate((pts[:, 2], residual)):
                    for side, sign in enumerate((-1, 1)):
                        limits = extrema[axis, k, side]
                        np.maximum.at(limits, bins, sign*values)
                        hits = np.flatnonzero(sign*values == limits[bins])
                        picks[axis, k, side, bins[hits]] = start + hits
            start += len(pts)
        indices.append(picks[picks >= 0])
        preview = xyz[np.unique(np.concatenate(indices))]
    return dict(grid=grid, preview=preview, center=center, slope=slope, count=len(xyz), mean=center[2], limits=(lo, hi), z=(low[2], high[2]),
                pitch=span/(shape-1), origin=low[:2])


def offset(layer, mode, value):
    return (0., value, value-layer['mean'])[mode]


def scale_limits(layers, mode, config):
    """Use written extrema for auto, and the displayed samples for 3 sigma."""
    if mode == 0:
        extrema = np.array([s['limits'] for _, s, _ in layers]) * 1000
    else:
        extrema = np.array([np.asarray(s['z']) + dz for _, s, dz in layers])
    low, high = extrema.min(), extrema.max()
    values = extrema.ravel()
    if config['mode'] == 'sigma3':
        values = np.concatenate([(s['grid'][:, :, 3]*1000 if mode == 0 else
                                  s['grid'][:, :, 2]+dz).ravel() for _, s, dz in layers])
    if config['mode'] == 'auto' and mode == 0:
        span = max(abs(low), abs(high), 1e-9)
        limits = (-span, span)
    else:
        limits = resolve_color_limits(values, mode=config['mode'], vmin=config.get('min'),
                                      vmax=config.get('max'), half_span=config.get('half_span'))
    return (low, high), Normalize(*limits)


def projection_height(surface, offset_mm, display_mode, gain, expansion):
    pts = surface['preview']
    z = pts[:, 2]
    if display_mode == 0:
        return z + offset_mm
    center = surface['center']
    residual = z-center[2]-(pts[:, :2]-center[:2]) @ surface['slope']
    if display_mode == 1:
        return residual*1000
    return z+offset_mm+(gain-1)*residual-expansion


_preview_worker = None


def _shutdown_preview():
    global _preview_worker
    if _preview_worker is not None:
        _preview_worker.shutdown(wait=True, cancel_futures=True)
        _preview_worker = None


def _executor():
    global _preview_worker
    if _preview_worker is None:
        from PyQt6.QtWidgets import QApplication
        _preview_worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="surface-frame")
        app = QApplication.instance()
        if not app.property('surfacePreviewShutdownConnected'):
            app.aboutToQuit.connect(_shutdown_preview)
            app.setProperty('surfacePreviewShutdownConnected', True)
    return _preview_worker


def aligned_surfaces(clouds, origin, basis, cancel):
    """Rebuild from the written points, never from pre-binned or converted previews."""
    def check():
        if cancel.is_set():
            raise CancelledError()

    result = {}
    for name, xyz in clouds.items():
        check()
        local = np.empty(xyz.shape, dtype=float)
        for start in range(0, len(xyz), 65536):
            check()
            block = slice(start, start+65536)
            local[block] = (xyz[block]-origin) @ basis.T
        result[name] = prepare(local, check)
        del local
    return result


class MultiSurface(QWidget):
    def __init__(self, host, combo, spin):
        super().__init__()
        self.items = {}
        self.frame_key = None
        self.frame_label = '主控写入坐标'
        self.pending = None
        self.signature = None
        self.poll = QTimer(self)
        self.poll.setInterval(60)
        self.poll.timeout.connect(self.finish_frame)
        self.coordinate_label = QLabel(self.frame_label)
        self.settings = {}
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        def choice(bar, title, options, slot):
            field = combo()
            field.addItems(options)
            field.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
            field.setMinimumContentsLength(4)
            field.currentIndexChanged.connect(slot)
            if title:
                bar.addWidget(QLabel(title))
            bar.addWidget(field)
            return field

        def number(bar, title, minimum, maximum, suffix, slot):
            field = spin()
            field.setDecimals(6 if suffix == ' mm' else 0)
            field.setRange(minimum, maximum)
            field.setSuffix(suffix)
            field.editingFinished.connect(slot)
            if title:
                bar.addWidget(QLabel(title))
            bar.addWidget(field)
            return field

        self.groups = QHBoxLayout()
        layout.addLayout(self.groups)
        bar = QHBoxLayout()
        self.groups.addLayout(bar)
        self.color = choice(bar, '着色', ['去倾斜残差', '特征颜色', '坐标高度'], self.draw)
        self.scope = choice(bar, '', ['统一色标', '独立色标'], self.draw)
        self.scope.setToolTip('独立模式下选择图层即可查看和调整该层色标，颜色不能跨层直接比较。')
        self.scale = ColorScaleButton(allow_global=False, default_cmap='turbo')
        self.configs = {}
        self.scale.configChanged.connect(self.change_scale)

        self.gain = choice(bar, '起伏', ['1×', '10×', '100×', '1000×'], self.draw)
        core = bar
        core.setSpacing(3)
        self.popup = QDialog(self, Qt.WindowType.Popup)
        popup = QVBoxLayout(self.popup)
        bar = QHBoxLayout()
        popup.addLayout(bar)
        bar.addWidget(self.scope)
        bar.addStretch()
        bar = QHBoxLayout()
        popup.addLayout(bar)
        self.gap = number(bar, '展开', 0, 1e5, ' mm', self.draw)
        self.alpha = number(bar, '不透明度', 0, 100, '%', self.draw)
        self.alpha.setValue(90)
        self.point_size = number(bar, '点大小', 0, 100, '', self.draw)
        self.point_size.setToolTip('0 为自动，大于 0 时指定点面积')
        bar.addStretch()
        bar = QHBoxLayout()
        popup.addLayout(bar)
        self.layer = choice(bar, '图层', [], self.select_layer)
        self.layer.setMaximumWidth(165)
        self.position = choice(bar, '', ['原始 Z', '偏移 Z', '指定均值 Z'], self.change_mode)
        self.value = number(bar, '', -1e6, 1e6, ' mm', self.save)
        more = QPushButton('设置 ▾')
        more.clicked.connect(lambda: self.show_settings(more))
        for title, slot in [('共面查看（临时均值归零）', self.coplanar), ('恢复测量坐标', lambda: self.reset_measurement())]:
            button = QPushButton(title)
            button.clicked.connect(slot)
            popup.addWidget(button)
        core.addStretch()
        bar = QHBoxLayout()
        bar.setSpacing(4)
        self.groups.addLayout(bar)
        self.section = choice(bar, '剖面 / 投影', ['关闭', 'XZ 剖面 · Y', 'YZ 剖面 · X',
                                            'XZ 投影', 'YZ 投影', 'XZ + YZ 投影', '四视图'], self.draw)
        self.height_mode = choice(bar, '', ['实际高度', '去倾斜残差', '跟随 3D'], self.draw)
        self.height_mode.setToolTip('实际高度含图层 Z 设置。跟随 3D 额外应用起伏放大和展开。')
        self.coord = number(bar, '', -1e6, 1e6, ' mm', self.draw)
        bar.addWidget(more)
        bar.addStretch()
        self.coordinate_label.setObjectName('mutedNote')
        for control in (self.color, self.section, self.gain, self.height_mode):
            control.setMinimumContentsLength(6 if control is not self.gain else 4)
            control.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToContents)
            control.currentTextChanged.connect(control.setToolTip)
        self.coordinate_label.setWordWrap(True)
        self.reset_measurement(False)
        layout.addWidget(self.coordinate_label)
        self.fig = Figure(figsize=(7, 5))
        self.canvas = host.make_canvas(self.fig)
        self.canvas.setMinimumSize(1, 1)
        layout.addWidget(self.canvas, 1)
        self.info = QLabel()
        self.info.setWordWrap(True)
        layout.addWidget(self.info)
        self.ax = None

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if hasattr(self,'groups'):
            direction = QHBoxLayout.Direction
            self.groups.setDirection(direction.TopToBottom if self.width()<700 else direction.LeftToRight)
            self.groups.setStretch(1,1 if self.width()>=700 else 0)

    def cancel_preview(self):
        self.poll.stop()
        if self.pending is not None:
            future,cancel = self.pending
            self.pending = None
            cancel.set()
            future.cancel()
        self.signature = None

    def show_settings(self, anchor):
        self.popup.adjustSize()
        self.popup.move(anchor.mapToGlobal(anchor.rect().bottomRight()) - self.popup.rect().topRight())
        self.popup.show()

    def coplanar(self):
        self.settings = {n:(s, 2, 0.) for n,s in self.items.items()}
        self.restore()
        self.draw()
        self.popup.hide()

    def reset_measurement(self, redraw=True):
        self.settings.clear()
        for combo, idx in ((self.color, 2), (self.gain, 0), (self.height_mode, 0)):
            with QSignalBlocker(combo):
                combo.setCurrentIndex(idx)
        self.gap.setValue(0)
        self.restore()
        if redraw:
            self.draw()
            self.popup.hide()

    def select_layer(self):
        self.restore()
        if self.scope.currentIndex():
            self.draw()

    def change_scale(self, config):
        name = self.layer.currentText() if self.scope.currentIndex() else None
        self.configs[self.color.currentIndex(), name] = config.copy()
        self.draw()

    def bind(self, records, shown, frame=None):
        sources = {n: records[n] for n in shown if records[n].get('snapshot') is not None
                   and records[n].get('operation',{}).get('quantity_kind')!='scalar_delta'
                   and records[n]['geometry'].kind in ('平面', '测点集')}
        self.indices = {n: i for i, n in enumerate(records)}
        key = None
        if frame is not None:
            origin = np.array(frame['origin'], dtype=float)
            basis = np.array(frame['basis'], dtype=float)
            key = (frame['name'], origin.tobytes(), basis.tobytes())
        if key != self.frame_key:
            # Do not carry an absolute Z override or section into another frame.
            self.settings.clear()
            self.configs.clear()
            self.coord.setValue(0)
            self.frame_key = key
        self.frame_label = '工件坐标系 · '+key[0] if key else '主控写入坐标'
        signature = (key, tuple((n, id(r['snapshot']['xyz'])) for n, r in sources.items()))
        if self.pending is not None:
            if self.signature == signature:
                return
            self.cancel_preview()
        if self.signature != signature:
            self.coordinate_label.setText(self.frame_label)
            self.coordinate_label.setToolTip('')
        if not key:
            self.signature = signature
            self.show_surfaces(records, shown)
            return
        if self.signature == signature:
            self.draw()
            return
        self.signature = signature
        clouds = {n: r['snapshot']['xyz'] for n, r in sources.items()}
        cancel = Event()
        if sum(map(len, clouds.values())) > 8000:
            future = _executor().submit(aligned_surfaces, clouds, origin, basis, cancel)
            self.pending = (future, cancel)
            self.show_surfaces({}, [])
            self.poll.start()
        else:
            try:
                self.apply_aligned(aligned_surfaces(clouds, origin, basis, cancel))
            except Exception as exc:
                self.signature = None
                self.show_surfaces({}, [])
                self.info.setText(f'坐标转换失败，请重新选择图层。{exc}')

    def finish_frame(self):
        if self.pending is None or not self.pending[0].done():
            return
        self.poll.stop()
        future, _ = self.pending
        self.pending = None
        try:
            self.apply_aligned(future.result())
        except Exception as exc:
            self.signature = None
            self.info.setText(f'坐标转换失败，请重新选择图层。{exc}')

    def apply_aligned(self, surfaces):
        skipped = [n for n, surface in surfaces.items() if surface is None]
        if skipped:
            self.coordinate_label.setText(self.frame_label + f' · {len(skipped)} 层无法投影')
        self.coordinate_label.setToolTip('XY 分布退化：' + '、'.join(skipped) if skipped else '')
        records = {n: dict(surface=s) for n, s in surfaces.items()}
        self.show_surfaces(records, list(records))

    def show_surfaces(self, records, shown):
        self.configs = {k: v for k, v in self.configs.items()
                        if k[1] is None or (k[1] in records and
                            (k[1] not in self.items or records[k[1]].get('surface') is self.items[k[1]]))}
        old = self.layer.currentText()
        self.items = {n: records[n]['surface'] for n in shown if records[n].get('surface')}
        self.settings = {n: v for n, v in self.settings.items()
                         if n in records and records[n].get('surface') is v[0]}
        self.layer.blockSignals(True)
        self.layer.clear()
        self.layer.addItems(list(self.items))
        self.layer.setCurrentText(old)
        self.layer.blockSignals(False)
        self.restore()
        self.draw()

    def restore(self):
        name = self.layer.currentText()
        _, mode, value = self.settings.get(name, (None, 0, 0))
        self.position.blockSignals(True)
        self.position.setCurrentIndex(mode)
        self.position.blockSignals(False)
        self.value.setValue(value)
        self.value.setEnabled(bool(mode))
        self.position.setEnabled(bool(self.items))

    def change_mode(self, mode):
        if self.items:
            self.value.setValue(self.items[self.layer.currentText()]['mean'] if mode == 2 else 0)
            self.value.setEnabled(bool(mode))
            self.save()

    def save(self):
        name = self.layer.currentText()
        if name in self.items:
            self.settings[name] = (self.items[name], self.position.currentIndex(), self.value.value())
            self.draw()

    def draw(self, *_):
        camera = (self.ax.elev, self.ax.azim) if self.ax is not None else (25, -58)
        self.fig.clear()
        section = self.section.currentIndex()
        four = section == 6
        profile = section in (1, 2)
        self.coord.setVisible(profile)
        self.height_mode.setVisible(section >= 3)
        effects = []
        if self.gain.currentIndex(): effects.append('起伏 '+self.gain.currentText())
        if self.gap.value(): effects.append(f'展开 {self.gap.value():g} mm')
        if any(v[1] for v in self.settings.values()): effects.append('图层 Z 已调整')
        if section >= 3: effects.append('投影 '+self.height_mode.currentText()+' · 跟随着色')
        if profile: effects.append('剖面为去倾斜残差')
        altered = (self.gain.currentIndex() or self.gap.value() or any(v[1] for v in self.settings.values())
                   or self.color.currentIndex()==0 or profile or (section>=3 and self.height_mode.currentIndex()==1))
        self.coordinate_label.setText(' · '.join([self.frame_label,
            ('示意/残差观察' if altered else '原始 Z')+' · '+self.color.currentText(), *effects]))
        self.coordinate_label.setStyleSheet('font-weight:bold;color:#c67415' if altered else '')
        area = [.005, .49, .38, .42] if four else [.01, .32 if section else .06, .79,
                                                   .65 if section else .91]
        self.ax = ax = self.fig.add_axes(area, projection='3d', proj_type='ortho')
        ax.view_init(*camera)
        mode = self.color.currentIndex()
        for control in (self.scope, self.scale):
            control.setVisible(mode != 1 and (control is not self.scale or not self.isHidden()))
            control.setEnabled(bool(self.items))
        if not self.items:
            ax.set_axis_off()
            if self.pending is not None:
                self.info.setText('正在按当前工件坐标系重算各层形貌…')
                self.canvas.draw_idle()
                return
            self.info.setText('请在左侧显示具有二维 XY 分布的测点集或平面。')
            self.canvas.draw_idle()
            return
        line = self.fig.add_axes([.12, .11, .72, .15]) if profile else None
        xy = self.fig.add_axes([.55,.52,.245,.36]) if four else None
        projections = {}
        if section >= 3:
            dimensions = [section-3] if section < 5 else [0, 1]
            for dim in dimensions:
                rect = ([.09+.48*dim, .12, .37, .23 if four else .17]
                        if len(dimensions) == 2 else [.11, .12, .82, .17])
                if four and self.canvas.height() < 330:
                    rect = [.125+.47*dim, .165, .33, .18]
                axis = projections[dim] = self.fig.add_axes(rect)
                axis.set(xlabel='XY'[dim]+' (mm)', ylabel=['Z (mm)', '残差 (µm)', '显示 Z (mm)'][self.height_mode.currentIndex()])
                if four:
                    axis.xaxis.label.set_size(8)
                    axis.yaxis.label.set_size(8)
                    axis.xaxis.labelpad = axis.yaxis.labelpad = 1
                axis.grid(alpha=.2)
                axis.tick_params(labelsize=8)
        if four:
            xy.set(xlabel='X (mm)', ylabel='Y (mm)', aspect='equal')
            xy.tick_params(labelsize=8)
        layers = []
        for n, s in self.items.items():
            _, method, value = self.settings.get(n, (None, 0, 0))
            layers.append((n, s, offset(s, method, value)))
        layers.sort(key=lambda t: t[1]['mean']+t[2], reverse=True)
        independent = bool(self.scope.currentIndex())
        scales = {}
        if mode != 1:
            groups = [(item[0], [item]) for item in layers] if independent else [(None, layers)]
            for key, group in groups:
                config = self.configs.get((mode, key), {'mode': 'auto', 'cmap': 'turbo'})
                extent, norm = scale_limits(group, mode, config)
                scales[key] = norm, colormaps[config['cmap']]
                if key is None or key == self.layer.currentText():
                    self.scale.set_data_context(extent, 'µm' if mode == 0 else 'mm')
                    self.scale.set_config(config)
        alpha = self.alpha.value()/100
        bounds = []
        for i, (name, s, dz) in enumerate(layers):
            color = ('#db712b', '#009486', '#3478ce', '#995ac5', '#b44b68', '#74952c')[self.indices[name] % 6]
            if mode != 1:
                norm, cmap = scales[name if independent else None]
            g = s['grid']
            xyz = g[:, :, :3].copy()
            xyz[:, :, 2] += dz
            data = xyz[:, :, 2].copy() if mode == 2 else g[:, :, 3]*1000
            xyz[:, :, 2] += (10**self.gain.currentIndex()-1)*g[:, :, 3] - i*self.gap.value()
            ok = np.isfinite(data)
            points = xyz[ok]
            bounds.extend((points.min(axis=0), points.max(axis=0)))
            faces = np.stack((xyz[:-1,:-1], xyz[1:,:-1], xyz[1:,1:], xyz[:-1,1:]), axis=2)
            valid = np.isfinite(faces).all(axis=(2, 3))
            if valid.sum() >= max(2, len(points)*.4):
                values = (data[:-1,:-1]+data[1:,:-1]+data[1:,1:]+data[:-1,1:])*.25
                ax.add_collection3d(Poly3DCollection(faces[valid], linewidths=0, alpha=alpha,
                    facecolors=color if mode == 1 else cmap(norm(values[valid]))))
            else:
                ax.scatter(*points.T, s=marker_area(len(points), self.point_size.value()), color=color if mode == 1 else cmap(norm(data[ok])),
                           alpha=alpha, depthshade=False)
            pv = (s['limits'][1]-s['limits'][0])*1000
            ax.plot([], [], [], color=color, lw=3, label=name[:14] if four else f"{name}   Z {s['mean']+dz:.5f} mm   PV {pv:.3f} µm")
            if projections:
                pts = s['preview']
                height = projection_height(s, dz, self.height_mode.currentIndex(),
                                           10**self.gain.currentIndex(), i*self.gap.value())
                values = sample_colors(s, dz, mode)
                colors = color if mode == 1 else cmap(norm(values))
                area = marker_area(len(pts), self.point_size.value())
                for dim, plot in projections.items():
                    plot.scatter(pts[:, dim], height, s=area, linewidths=0, color=colors, alpha=alpha)
                if four:
                    xy.scatter(pts[:, 0], pts[:, 1], s=area, linewidths=0, color=colors, alpha=alpha)
            if line is not None:
                axis = 2-section
                j = round((self.coord.value()-s['origin'][axis])/s['pitch'][axis])
                if 0 <= j < g.shape[axis] and np.isfinite(np.take(g, j, axis=axis)[:, 3]).any():
                    strip = np.take(g, j, axis=axis)
                    line.plot(strip[:, 1-axis], strip[:, 3]*1000, '.-', ms=3, color=color)
        ax.auto_scale_xyz(*np.asarray(bounds).T)
        ax.set(xlabel='X (mm)', ylabel='Y (mm)', zlabel='显示 Z (mm)')
        ax.set_box_aspect((1.6, 1, .75))
        if four:
            # Host theme handling follows axes legends, including on theme changes.
            ax.legend(loc='upper center', bbox_to_anchor=(.5, 1), bbox_transform=self.fig.transFigure,
                      fontsize=8, frameon=False, ncol=3)
            ax.tick_params(labelsize=7, pad=0)
            for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
                axis.labelpad = -4
                axis.set_major_locator(ticker.MaxNLocator(3))
        else:
            ax.legend(loc='upper center', fontsize=8, frameon=False, ncol=2)
        if mode != 1:
            key = self.layer.currentText() if independent else None
            norm, cmap = scales[key]
            axis = self.fig.add_axes([.84,.49,.021,.37] if four else [.84,.36,.021,.48])
            axis.set_title(key if independent else '统一', fontsize=9)
            self.fig.colorbar(ScalarMappable(norm, cmap), cax=axis,
                              label='Z (mm)' if mode == 2 else '去倾斜残差 (µm)')
        if line is not None:
            line.set(xlabel=('X' if section == 1 else 'Y')+' (mm)', ylabel='残差 (µm)')
            line.grid(alpha=.2)
            if not line.has_data():
                line.text(.5, .5, '截面超出范围', transform=line.transAxes, ha='center')
        self.info.setText(f'共 {len(layers)} 层 · 网格预览。' 
                          'Z 设置仅在此视图生效，展开和放大不参与统计。')
        if projections:
            sampled = any(s['count'] > len(s['preview']) for _, s, _ in layers)
            scope = '投影显示抽样，保留分段极值' if sampled else '投影覆盖全部写入点'
            detail = ['含图层 Z 设置，不含展开和放大', '各层独立去倾斜', '含起伏放大与展开，仅供显示'][self.height_mode.currentIndex()]
            self.info.setText(f'共 {len(layers)} 层 · {scope} · {detail}。投影跟随 3D 着色。')
        if self.frame_key:
            for plot in self.fig.axes:
                for axis in 'xyz':
                    getter = getattr(plot, 'get_'+axis+'label', None)
                    if getter and '(mm)' in getter():
                        getattr(plot, 'set_'+axis+'label')(getter().replace(' (mm)', '′ (mm)'))
        if independent and mode != 1:
            self.info.setText(self.info.text() + ' 独立色标仅显示当前图层范围，跨层请比较数值。')
        self.canvas.draw_idle()


def marker_area(count, manual=0):
    return float(manual) if manual > 0 else float(np.clip(1200/np.sqrt(max(1, count)), 3, 36))


def sample_colors(surface, dz, mode):
    points = surface['preview']
    if mode == 2:
        return points[:, 2] + dz
    return (points[:, 2] - surface['center'][2] -
            (points[:, :2] - surface['center'][:2]) @ surface['slope']) * 1000
