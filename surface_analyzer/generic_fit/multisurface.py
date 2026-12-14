"""Bounded previews of measured surfaces in their original write coordinates."""
import numpy as np
from matplotlib import colormaps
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
    return dict(grid=grid, mean=center[2], limits=(lo, hi), z=(low[2], high[2]),
                pitch=span/(shape-1), origin=low[:2])


def offset(layer, mode, value):
    return (0., value, value-layer['mean'])[mode]


class MultiSurface(QWidget):
    def __init__(self, host, combo, spin):
        super().__init__()
        self.items = {}
        self.settings = {}
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        def row():
            bar = QHBoxLayout()
            layout.addLayout(bar)
            return bar

        def choice(bar, title, options, slot):
            field = combo()
            field.addItems(options)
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

        bar = row()
        self.color = choice(bar, '着色', ['去倾斜残差', '特征颜色', '坐标高度'], self.draw)
        self.gain = choice(bar, '起伏', ['1×', '10×', '100×', '1000×'], self.draw)
        self.gap = number(bar, '展开', 0, 1e5, ' mm', self.draw)
        self.alpha = number(bar, '不透明度', 0, 100, '%', self.draw)
        self.alpha.setValue(90)
        bar.addStretch()
        bar = row()
        self.layer = choice(bar, '图层', [], self.restore)
        self.layer.setMaximumWidth(165)
        self.position = choice(bar, '', ['原始 Z', '偏移 Z', '指定均值 Z'], self.change_mode)
        self.value = number(bar, '', -1e6, 1e6, ' mm', self.save)
        self.section = choice(bar, '截面', ['关闭', 'XZ · Y', 'YZ · X'], self.draw)
        self.coord = number(bar, '', -1e6, 1e6, ' mm', self.draw)
        bar.addStretch()
        self.fig = Figure(figsize=(7, 5))
        self.canvas = host.make_canvas(self.fig)
        layout.addWidget(self.canvas, 1)
        self.info = QLabel()
        self.info.setWordWrap(True)
        layout.addWidget(self.info)
        self.ax = None

    def bind(self, records, shown):
        old = self.layer.currentText()
        self.indices = {n: i for i, n in enumerate(records)}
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
        self.coord.setEnabled(bool(section))
        self.ax = ax = self.fig.add_axes([.01, .28 if section else .06, .79,
                                          .69 if section else .91], projection='3d', proj_type='ortho')
        ax.view_init(*camera)
        if not self.items:
            ax.set_axis_off()
            self.info.setText('请在左侧选择有二维 XY 分布的测点集或平面，Ctrl 可多选。')
            self.canvas.draw_idle()
            return
        line = self.fig.add_axes([.12, .11, .72, .15]) if section else None
        mode = self.color.currentIndex()
        layers = []
        for n, s in self.items.items():
            _, method, value = self.settings.get(n, (None, 0, 0))
            layers.append((n, s, offset(s, method, value)))
        layers.sort(key=lambda t: t[1]['mean']+t[2], reverse=True)
        limit = max(1e-9, max(abs(r)*1000 for _, s, _ in layers for r in s['limits']))
        norm = Normalize(-limit, limit) if mode != 2 else Normalize(
            min(s['z'][0]+dz for _, s, dz in layers), max(s['z'][1]+dz for _, s, dz in layers))
        cmap = colormaps['turbo']
        alpha = self.alpha.value()/100
        bounds = []
        for i, (name, s, dz) in enumerate(layers):
            color = ('#db712b', '#009486', '#3478ce', '#995ac5', '#b44b68', '#74952c')[self.indices[name] % 6]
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
                ax.scatter(*points.T, s=5, color=color if mode == 1 else cmap(norm(data[ok])),
                           alpha=alpha, depthshade=False)
            pv = (s['limits'][1]-s['limits'][0])*1000
            ax.plot([], [], [], color=color, lw=3, label=f"{name}   Z {s['mean']+dz:.5f} mm   PV {pv:.3f} µm")
            if line is not None:
                axis = 2-section
                j = round((self.coord.value()-s['origin'][axis])/s['pitch'][axis])
                if 0 <= j < g.shape[axis] and np.isfinite(np.take(g, j, axis=axis)[:, 3]).any():
                    strip = np.take(g, j, axis=axis)
                    line.plot(strip[:, 1-axis], strip[:, 3]*1000, '.-', ms=3, color=color)
        ax.auto_scale_xyz(*np.asarray(bounds).T)
        ax.set(xlabel='X (mm)', ylabel='Y (mm)', zlabel='显示 Z (mm)')
        ax.set_box_aspect((1.6, 1, .75))
        ax.legend(loc='upper center', fontsize=8, frameon=False, ncol=2)
        if mode != 1:
            self.fig.colorbar(ScalarMappable(norm, cmap), cax=self.fig.add_axes([.85,.36,.021,.48]),
                              label='Z (mm)' if mode == 2 else '去倾斜残差 (µm)')
        if line is not None:
            line.set(xlabel=('X' if section == 1 else 'Y')+' (mm)', ylabel='残差 (µm)')
            line.grid(alpha=.2)
            if not line.has_data():
                line.text(.5, .5, '截面超出范围', transform=line.transAxes, ha='center')
        self.info.setText(f'共 {len(layers)} 层 · 主控写入坐标 · 独立一阶去倾斜 · 网格预览，截面取邻近格点。'
                          'Z 设置仅在此视图生效，展开和放大不参与统计。')
        self.canvas.draw_idle()
