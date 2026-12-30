"""Isolated, read-only full-resolution session. No preview DataFrame is published."""
from pathlib import Path
from queue import SimpleQueue
from threading import Event, Thread, Lock
from time import monotonic

import numpy as np
from PyQt6 import QtCore, QtWidgets as W
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from matplotlib.transforms import Affine2D
from matplotlib.widgets import RectangleSelector

from .format_extensions import ReadContext
from .native_plane import NativePlane
from .readers import plux


_busy = Lock()


def run_job(path, plane, pipeline, roi, messages, stop):
    ctx = ReadContext(lambda p,s: messages.put(('progress', f'{s}  {p}%')), stop)
    if not _busy.acquire(blocking=False):
        messages.put(('error','上一份全量任务仍在退出，请稍后重试'))
        messages.put(('done',None))
        return
    try:
        first = plane is None
        if first:
            original = path.stat()
            plane = NativePlane(*plux.read(path, ctx, native=True), ctx.check_cancel)
            messages.put(('plane', plane))
        result = plane.measure(pipeline, roi, ctx.report)
        ctx.check_cancel()
        messages.put(('result', result))
        if first:
            def unchanged():
                now = path.stat()
                return (original.st_mtime_ns,original.st_size)==(now.st_mtime_ns,now.st_size)
            if not unchanged():
                raise ValueError('源文件已变化，请重新打开')
            image, note = plux.read(path, ctx, optical_only=True)
            if not unchanged():
                raise ValueError('读取光学层期间文件变化，请重新打开')
            messages.put(('image', (image,note)))
    except Exception as exc:
        messages.put(('error', str(exc) or type(exc).__name__))
    finally:
        _busy.release()
        messages.put(('done', None))


class NativeView(W.QDialog):
    def __init__(self, parent, path):
        super().__init__(parent)
        self.path = Path(path)
        self.setWindowTitle('全量面型 · 独立只读 · '+self.path.name)
        self.resize(920,680)
        self.plane = self.roi = self.result = self.optical = None
        self.pipeline = []
        layout = W.QVBoxLayout(self)
        bar = W.QHBoxLayout()
        layout.addLayout(bar)
        self.angle = W.QDoubleSpinBox()
        self.angle.setRange(-360,360)
        self.angle.setDecimals(5)
        self.angle.setSuffix('°')
        self.angle.setPrefix('Rz ')
        self.zero = W.QCheckBox('中心归零')
        self.flip = W.QCheckBox('反转 Z')
        self.apply = W.QPushButton('应用姿态并恢复全幅')
        self.apply.clicked.connect(self.reset)
        self.overlay = W.QCheckBox('叠加光学图')
        self.overlay.setEnabled(False)
        self.overlay.toggled.connect(lambda: self.paint_map())
        self.cancel = W.QPushButton('取消计算')
        self.cancel.clicked.connect(self.abort)
        self.inputs = [self.angle,self.zero,self.flip,self.apply]
        for item in self.inputs+[self.overlay,self.cancel]:
            bar.addWidget(item)
        self.canvas = FigureCanvasQTAgg(Figure(figsize=(7,4), layout='constrained'))
        layout.addWidget(self.canvas,1)
        self.ax = self.canvas.figure.subplots()
        self.colorbar = None
        self.selector = RectangleSelector(self.ax,self.select,button=[1],minspanx=3,
                                          minspany=3,spancoords='pixels')
        self.canvas.mpl_connect('scroll_event', self.zoom)
        self.summary = W.QLabel()
        self.summary.setWordWrap(True)
        self.status = W.QLabel()
        self.status.setWordWrap(True)
        for label in (self.summary,self.status):
            layout.addWidget(label)
        self.timer = QtCore.QTimer(self)
        self.timer.timeout.connect(self.poll)
        self.start()

    def reset(self):
        self.pipeline = [f'RZ({self.angle.value()},0,0)']
        if self.zero.isChecked():
            self.pipeline.append('ORIGIN(0,0)')
        if self.flip.isChecked():
            self.pipeline.append('FLIPZ')
        self.roi = None
        self.start()
        self.paint_map(True)

    def select(self, a, b):
        if self.timer.isActive():
            return
        self.roi = (*sorted((a.xdata,b.xdata)), *sorted((a.ydata,b.ydata)))
        self.start()
        self.paint_map()

    def start(self):
        self.result = None
        self.summary.setText('等待全量结果 · 预览仅用于显示')
        self.status.setText('正在准备…')
        self.selector.set_active(False)
        for item in self.inputs:
            item.setEnabled(False)
        self.cancel.setEnabled(True)
        self.stop, self.messages = Event(), SimpleQueue()
        self.last = monotonic()
        Thread(target=run_job,daemon=True,args=(self.path,self.plane,self.pipeline,
               self.roi,self.messages,self.stop)).start()
        self.timer.start(80)

    def abort(self):
        self.stop.set()
        self.status.setText('已请求取消，等待当前读取结束…')

    def done(self, code):
        self.stop.set()
        self.timer.stop()
        self.plane = self.optical = None
        self.messages = None
        super().done(code)

    def poll(self):
        if monotonic()-self.last > 15:
            self.status.setText('超过 15 秒未更新，可能正在等待磁盘或网络，可取消或关闭')
        while not self.messages.empty():
            kind, value = self.messages.get()
            self.last = monotonic()
            if kind == 'done':
                self.timer.stop()
                self.cancel.setEnabled(False)
                self.selector.set_active(self.plane is not None)
                for item in self.inputs:
                    item.setEnabled(self.plane is not None)
                if self.stop.is_set():
                    self.status.setText('已取消剩余任务')
                    if self.result is None:
                        self.summary.setText('已取消 · 无有效结果')
                return
            if self.stop.is_set():
                continue
            if kind in ('error','progress'):
                self.status.setText(value)
                if kind=='error' and self.result is None:
                    self.summary.setText('无有效结果')
            elif kind=='plane':
                self.plane = value
                self.paint_map(True)
            elif kind=='image':
                self.optical, note = value
                self.overlay.setEnabled(self.optical is not None)
                self.status.setText(note or '滚轮缩放 · 拖动框选矩形 ROI · 姿态以原始矩阵为准')
            elif kind=='result':
                self.result = value
                self.summary.setText(('{n:,} 点   Mean Z {mean_z:.9g} mm   PV {pv:.7g} µm   '
                    'TTV {ttv:.7g} µm   RMS {rms:.7g} µm   3σ {std3:.7g} µm   '
                    'Rx {rx:.7g} µrad   Ry {ry:.7g} µrad').format(**value)
                    +'\n'+'     '.join(f'{k} (mm)  '+', '.join(f'{v:.9g}' for v in (x,y,z))
                                    for k,(z,x,y,_,_) in value['peaks'].items() if k.startswith('Z')))
                self.status.setText('全量计算完成 · 滚轮缩放，拖动框选 ROI')
                self.paint_map()

    def zoom(self, event):
        if event.inaxes is self.ax and self.plane is not None:
            scale = .7 if event.step>0 else 1/.7
            for center, bounds, setter in ((event.xdata,self.ax.get_xlim(),self.ax.set_xlim),
                                           (event.ydata,self.ax.get_ylim(),self.ax.set_ylim)):
                setter(center+(np.asarray(bounds)-center)*scale)
            self.paint_map()

    def paint_map(self, reset=False):
        p = self.plane
        ax = self.ax
        for artist in list(ax.images)+list(ax.lines):
            artist.remove()
        m, sign = p.pose(self.pipeline)
        h,w = p.raw.shape
        dx,dy = p.dx,p.dy
        extent = (-dx/2,(w-.5)*dx,-dy/2,(h-.5)*dy)
        if reset:
            x,y,_ = m @ [[extent[0],extent[1]]*2,[extent[2]]*2+[extent[3]]*2,[1]*4]
            ax.set_xlim(x.min(),x.max())
            ax.set_ylim(y.min(),y.max())
        ax.set(xlabel='X (mm)', ylabel='Y (mm)', title='Z (µm) · 红圈最高 / 蓝圈最低')
        trans = Affine2D(m)+ax.transData
        l,r,b,t = p.window(m,(*ax.get_xlim(),*ax.get_ylim()))
        if r>l and t>b:
            step = max(1,int(np.ceil(max(r-l,t-b)/1200)))
            patch = p.raw[b:t:step,l:r:step]*sign
            x0,y0 = (l-step/2)*dx,(b-step/2)*dy
            bounds = (x0,x0+patch.shape[1]*dx*step,y0,y0+patch.shape[0]*dy*step)
            opts = dict(origin='lower',transform=trans,interpolation='nearest')
            if self.overlay.isChecked():
                ax.imshow(self.optical,extent=extent,**opts)
            limits = {}
            if self.result:
                peaks = self.result['peaks']
                limits = dict(vmin=peaks['Zmin'][0]*1000,vmax=peaks['Zmax'][0]*1000)
                for k,color in [('Zmin','blue'),('Zmax','red')]:
                    ax.plot(*peaks[k][1:3],'o',mec=color,mfc='none',mew=2)
            artist = ax.imshow(patch,extent=bounds,cmap='turbo',alpha=.5 if self.overlay.isChecked() else 1,
                      **limits,**opts)
            if self.colorbar is None:
                self.colorbar = self.canvas.figure.colorbar(artist,ax=ax,label='Z (µm)')
            else:
                self.colorbar.update_normal(artist)
        if self.roi:
            x,X,y,Y = self.roi
            ax.plot([x,X,X,x,x],[y,y,Y,Y,y],'k--')
        self.canvas.draw_idle()


def open_native(parent):
    path,_ = W.QFileDialog.getOpenFileName(parent,'全量面型分析','','Sensofar (*.plux *.PLUX)')
    if path:
        view = NativeView(parent,path)
        view.exec()
        view.deleteLater()
