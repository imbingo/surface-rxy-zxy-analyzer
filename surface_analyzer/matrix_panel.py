"""Main single-layer workspace for matrices too large to materialize as XYZ."""
from pathlib import Path
import numpy as np
from PyQt6 import QtCore, QtWidgets as W
from .theme import ThemedFigureCanvas as FigureCanvasQTAgg
from .widgets import NoWheelDoubleSpinBox
from matplotlib.figure import Figure
from matplotlib.transforms import Affine2D
from matplotlib.widgets import RectangleSelector
from .format_extensions import ReadContext
from .readers import plux

NOTICE = '全量矩阵暂不支持此操作。请在导入策略选择抽样计算后重新导入，或导入较小的区域。'


def blocked(host):
    if getattr(host,'matrix_panel',None) is not None:
        host._show_status(NOTICE,8000)
        return True
    return False


def detach(host):
    panel = getattr(host,'matrix_panel',None)
    if panel is not None:
        host.matrix_panel = None
        panel.hide()
        panel.plane = panel.image = None
        panel.deleteLater()
        host.canvas.show()
        host.projection_toolbar.show()


def decode_view(view):
    from .pose_operations import valid_action
    versioned = isinstance(view,dict)
    if versioned and view.get('version') != 2:
        raise ValueError('未知矩阵视图版本')
    controls = view.get('controls') if versioned else view
    if not isinstance(controls,(tuple,list)) or len(controls)!=4:
        raise ValueError('矩阵视图参数不完整')
    angle,zero,flip,roi = controls
    def number(v):
        return type(v) in (float,int) and -1e308 <= v <= 1e308 or isinstance(v,np.floating) and np.isfinite(v)
    if not number(angle) or abs(angle)>360 or type(zero)!=bool or type(flip)!=bool:
        raise ValueError('矩阵姿态参数无效')
    if roi is not None:
        if (not isinstance(roi,(tuple,list)) or len(roi)!=4 or not all(map(number,roi))
                or roi[0]>=roi[1] or roi[2]>=roi[3]):
            raise ValueError('矩阵选区无效')
        roi = tuple(roi)
    if versioned:
        pipeline = view.get('pipeline')
        if not isinstance(pipeline,(tuple,list)) or not all(valid_action(a) for a in pipeline):
            raise ValueError('矩阵姿态管线无效')
        pipeline = list(pipeline)
    else:
        pipeline = [f'RZ({float(angle)},0,0)']
        if zero:
            pipeline.append('ORIGIN(0,0)')
        if flip:
            pipeline.append('FLIPZ')
    return angle,flip,roi,pipeline


def attach(host,source,path,reader=None):
    view = (reader or {}).get('matrix_view')
    restored = decode_view(view) if view is not None else None
    panel = MatrixPanel(host,source,path)
    if restored:
        angle,flip,panel.roi,panel.pipeline = restored
        panel.angle.setValue(angle)
        panel._applied_angle = angle
        panel.flip.setChecked(flip)
        panel.restore_shift_history()
        panel.paint_map(True)
    detach(host)
    host.matrix_panel = panel
    host.canvas.hide()
    host.projection_toolbar.hide()
    host.plot_workspace_panel.layout().addWidget(panel,1)
    host.df_raw = host.absolute_raw_df = host.active_idx = host.manual_mask = None
    host._analysis_z_full = host._trans_cache_data = host._effective_roi_mask_cache = None
    host.high_order_models = {}
    host._high_order_inputs = host._workspace_live_snapshot = None
    host.transform_pipeline = []
    host._update_pipeline_label()
    with QtCore.QSignalBlocker(host.cb_filter):
        host.cb_filter.setCurrentIndex(0)
    host._sync_filter_enabled()
    host.display_surface_mode = 'raw'
    host.current_source_name = Path(path).name
    host.lbl_source.setText('当前数据: '+host.current_source_name)
    host.optical_overlay = None
    host.xy_raster.reset()
    host._import_mapping_ready = True
    host._point_selection_ready = False
    host._clear_result_labels()
    host.workflow_tabs.setCurrentIndex(0)
    panel.show()
    panel.begin()


class MatrixPanel(W.QWidget):
    def __init__(self, host, plane, path):
        super().__init__(host.plot_workspace_panel)
        self.host,self.plane,self.path = host,plane,Path(path)
        settings = host._current_recipe_dict()
        self.reader = {key:settings[key] for key in ('input','large_file','units')}
        self.pipeline,self.roi,self.result = [],None,None
        self.image = plane.overlay.image if plane.overlay else None
        self.pending_image = bool(getattr(plane,'optical_member',''))
        self.generation = 0
        layout = W.QVBoxLayout(self)
        layout.setContentsMargins(0,0,0,0)
        self.tools = W.QHBoxLayout()
        layout.addLayout(self.tools)
        self.angle = NoWheelDoubleSpinBox()
        self.angle.setRange(-360,360)
        self.angle.setDecimals(5)
        self.angle.setPrefix('Rz ')
        self.angle.setSuffix('°')
        self.shift_button = W.QPushButton('平移归零')
        self.shift_button.clicked.connect(self.zero_current)
        self.back_button = W.QPushButton('撤销归零')
        self.back_button.clicked.connect(lambda: self.undo_shift())
        self._shifts = []
        self._redone = []
        self._applied_angle = 0.
        self.flip = W.QCheckBox('反转 Z')
        self.apply = W.QPushButton('应用并恢复全幅')
        self.apply.clicked.connect(self.reset)
        self.overlay = W.QCheckBox('叠加光学图')
        self.overlay.setEnabled(self.image is not None)
        self.overlay.toggled.connect(lambda:self.paint_map())
        from .spatial_dialog import open_evaluation
        evaluate = W.QPushButton("空间滤波评估…")
        evaluate.setStyleSheet("padding: 3px 8px;")
        evaluate.setMinimumSize(evaluate.sizeHint())
        evaluate.clicked.connect(lambda: open_evaluation(host))
        for group in ((self.angle,self.flip,self.shift_button,self.back_button),(self.apply,self.overlay,evaluate)):
            bar = W.QHBoxLayout()
            for item in group:
                bar.addWidget(item)
            bar.addStretch()
            self.tools.addLayout(bar)
        self.canvas = FigureCanvasQTAgg(Figure(layout='constrained'))
        layout.addWidget(self.canvas,1)
        fig = self.canvas.figure
        self.surface = fig.add_subplot(221,projection='3d')
        self.ax = fig.add_subplot(222)
        self.xz,self.yz = fig.add_subplot(223),fig.add_subplot(224)
        self.selector = RectangleSelector(self.ax,self.select,button=[1],minspanx=3,minspany=3,spancoords='pixels')
        self.canvas.mpl_connect('scroll_event',self.zoom)
        self.summary = W.QLabel('滚轮缩放 · 在 XY 图拖动框选矩形 ROI')
        self.summary.setWordWrap(True)
        layout.addWidget(self.summary)
        self.colorbar = None
        self.canvas.mpl_connect('button_press_event', self.query)
        self.paint_map(True)
        for control in [host.workflow_tabs.tabBar(),host.btn_export_report,host.btn_import_recipe,
                        host.btn_export_workspace,host.btn_apply_map,host.btn_batch,host.btn_data_preview]:
            control.installEventFilter(self)

    def resizeEvent(self,event):
        super().resizeEvent(event)
        direction = W.QBoxLayout.Direction
        if hasattr(self,'tools'):
            width = sum(self.tools.itemAt(i).minimumSize().width() for i in range(self.tools.count()))
            self.tools.setDirection(direction.TopToBottom if self.width()<width+16 else direction.LeftToRight)

    def query(self,event):
        if event.inaxes is not self.ax or event.button!=3 or self.plane is None:
            return
        p = self.plane
        m,sign = p.pose(self.pipeline)
        transform = m @ p.pixel_to_xy
        u,v,_ = np.linalg.solve(transform,[event.xdata,event.ydata,1])
        c,r = round(u),round(v)
        if 0<=r<p.raw.shape[0] and 0<=c<p.raw.shape[1]:
            x,y,_ = transform @ [c,r,1]
            z = p.raw[r,c]*p.z_scale_to_mm*sign
            label = f'{z:.10g} mm' if np.isfinite(z) else '无数据'
            self.host._show_status(f'原始行列 ({r},{c})  X={x:.8g}  Y={y:.8g}  Z={label}',8000)

    def eventFilter(self,obj,event):
        if self.host.matrix_panel is self and event.type() in (QtCore.QEvent.Type.MouseButtonPress,
                QtCore.QEvent.Type.KeyPress,QtCore.QEvent.Type.Wheel):
            if obj is self.host.workflow_tabs.tabBar() and hasattr(event,'pos') and obj.tabAt(event.pos())==0:
                return False
            return blocked(self.host)
        return False

    def view_state(self):
        return dict(version=2,pipeline=tuple(self.pipeline),
                    controls=(self._applied_angle,False,self.pipeline.count('FLIPZ')%2==1,self.roi))

    def restore_shift_history(self):
        # Reconstruct one undo point for a saved translation, including legacy ORIGIN.
        for i in reversed(range(len(self.pipeline))):
            action = self.pipeline[i]
            if action=='ORIGIN(0,0)' or action.startswith('SHIFT('):
                previous = self.pipeline[:i]+self.pipeline[i+1:]
                roi = self.roi
                if roi is not None:
                    delta = self.plane.pose(previous)[0][:2,2]-self.plane.pose(self.pipeline)[0][:2,2]
                    roi = tuple(np.asarray(roi)+np.repeat(delta,2))
                self._shifts.append(('平移归零',previous,roi))
                break

    def zero_current(self):
        if self.host._task_thread is not None or self.result is None:
            return
        from .pose_operations import shift_action
        l,r,b,t = self.result['valid_bounds']
        dx,dy = -l/2-r/2,-b/2-t/2
        self._redone.clear()
        self._shifts.append(('平移归零',self.pipeline.copy(),self.roi))
        del self._shifts[:-32]
        self.pipeline.append(shift_action(dx,dy))
        if self.roi is not None:
            l,r,b,t = self.roi
            self.roi = l+dx,r+dx,b+dy,t+dy
        self.ax.set_xlim(np.asarray(self.ax.get_xlim())+dx)
        self.ax.set_ylim(np.asarray(self.ax.get_ylim())+dy)
        self.begin()

    def undo_shift(self, redo=False):
        source,target = (self._redone,self._shifts) if redo else (self._shifts,self._redone)
        if self.host._task_thread is None and source:
            target.append(('平移归零',self.pipeline.copy(),self.roi))
            _,self.pipeline,self.roi = source.pop()
            self.paint_map(True)
            self.begin()

    def reset(self, *, clear_pose=False):
        if self.host._task_thread is not None:
            return
        self._shifts.clear()
        self._redone.clear()
        if not clear_pose and any(a.startswith('SHIFT(') for a in self.pipeline):
            delta = self.angle.value()-self._applied_angle
            if delta:
                self.pipeline.append(f'RZ({delta%360},0,0)')
            if self.flip.isChecked() != (self.pipeline.count('FLIPZ')%2==1):
                self.pipeline.append('FLIPZ')
            self._applied_angle = self.angle.value()
        else:
            self.update_pipeline()
        self.roi = None
        self.begin()

    def update_pipeline(self):
        self._applied_angle = self.angle.value()
        self.pipeline = [f'RZ({self.angle.value()},0,0)']
        if self.flip.isChecked():
            self.pipeline.append('FLIPZ')

    def select(self,a,b):
        if self.host._task_thread is None:
            self.roi = (*sorted((a.xdata,b.xdata)),*sorted((a.ydata,b.ydata)))
            self.begin()

    def status(self):
        h,w = self.plane.raw.shape
        n = f"{self.result['n']:,}" if self.result else '—'
        self.host.lbl_import_status.setText(f'原生矩阵 {w}×{h} ｜ 有效 {self.plane.count:,} ｜ ROI 参与 {n} ｜ XY 显示 {self.displayed:,} ｜ 全量计算')

    def begin(self):
        host = self.host
        self.back_button.setEnabled(bool(self._shifts))
        self.host._sync_history_actions()
        self.generation += 1
        token = self.generation
        self.result = host.last_metrics = host.current_coeffs = host._single_display_metrics = None
        host._clear_result_labels()
        self.summary.setText('全量计算中 · 预览仅用于显示')
        self.paint_map(self.roi is None)
        self.draw_other()
        self.status()
        plane, pipeline, roi = self.plane, tuple(self.pipeline), self.roi

        def current():
            return host.matrix_panel is self and token==self.generation and not host._closing_after_task and not host._window_destroyed

        def schedule(fn):
            if current():
                if host._task_thread is None:
                    fn()
                else:
                    QtCore.QTimer.singleShot(80,lambda:schedule(fn))

        def failure(message):
            if current():
                self.summary.setText(message)
                self.status()

        p97 = 'p97_half' in host._single_metric_config()['visible']
        def work(progress,cancel):
            return plane.measure(pipeline,roi,ReadContext(progress,cancel).report,p97=p97)

        def done(out):
            if not current():
                return
            self.result = out
            host.current_coeffs = out['coeffs']
            a,b,c = host.current_coeffs
            host.lbl_eqn.setText(f'Z = {a:.4f}·X + {b:.4f}·Y + {c:.4f}')
            host.last_metrics = {k:out[k] for k in ('a','b','c','mean_z','pv','ttv','rms','rx','ry','std3')}
            if 'p97_half' in out:
                host.last_metrics['p97_half'] = out['p97_half']
            host._single_display_metrics = host.last_metrics
            for field,label in host._judgment_metric_labels('single').items():
                if field in out:
                    label.setText(f'{out[field]:.7g}')
            host._refresh_judgment('single',host.last_metrics)
            self.summary.setText('   '.join(f'{k} XYZ (mm)  {x:.8g}, {y:.8g}, {z:.8g}'
                for k,(z,x,y,_,_) in out['peaks'].items() if k.startswith('Z'))+'   · XY 拖动框选 / 右键查点')
            self.paint_map()
            self.draw_other()
            self.status()
            if self.pending_image:
                QtCore.QTimer.singleShot(0,lambda:schedule(optics))

        def optics():
            path = self.path
            def load(progress,cancel):
                from .file_workspace import fingerprint
                before = fingerprint(path)
                if before!=plane.fingerprint:
                    raise ValueError('光学源文件已改变，请重新导入')
                image = plux.read(path,ReadContext(progress,cancel),optical_only=True)
                if fingerprint(path)!=before:
                    raise ValueError('光学源文件已改变')
                return image
            def show(payload):
                if current():
                    self.image,note = payload
                    self.pending_image = False
                    self.overlay.setEnabled(self.image is not None)
                    if note:
                        host._show_status(note,8000)
            def skip(reason):
                if current():
                    self.pending_image = False
                    host._show_status(f'光学底图未加载：{reason}。高度结果不受影响。',8000)
            host._run_background_task('读取光学底图',load,show,on_error=skip,
                                      on_cancel=lambda:skip('已取消'))

        QtCore.QTimer.singleShot(0,lambda:schedule(lambda:host._run_background_task(
            '全量矩阵分析',work,done,on_error=failure,on_cancel=lambda:failure('计算已取消，点击应用可重新计算'))))

    def draw_other(self):
        p = self.plane
        m,sign = p.pose(self.pipeline)
        m = m @ p.pixel_to_xy
        ax = self.surface
        ax.clear()
        l,r,b,t = p.window(self.plane.pose(self.pipeline)[0], self.roi)
        if l>=r or b>=t:
            l=r=b=t=0
        stride = max(1,int(np.ceil(max(r-l,t-b)/100)))
        z = p.raw[b:t:stride,l:r:stride].astype(float)*(sign*p.z_scale_to_mm)
        v,u = np.indices(z.shape)*stride
        u += l
        v += b
        x,y = (m[i,0]*u+m[i,1]*v+m[i,2] for i in (0,1))
        if self.roi:
            z[~p.roi_mask(x,y,self.roi,p.pose(self.pipeline)[0])] = np.nan
        valid = np.isfinite(z)
        ax.scatter(x[valid],y[valid],z[valid],c=z[valid],cmap='turbo',s=2)
        ax.set(xlabel='X',ylabel='Y',title='Z (mm)')
        for i,view in enumerate((self.xz,self.yz)):
            view.clear()
            view.set(xlabel='XY'[i]+' (mm)',ylabel='Z (mm)')
            if self.result:
                centers,low,high = self.result['envelopes'][i]
                keep = np.isfinite(low)
                view.vlines(centers[keep],low[keep],high[keep],lw=.7)
                view.scatter(centers[keep],low[keep],s=1)
                for key,color in [('Zmin','blue'),('Zmax','red')]:
                    z,x,y,_,_ = self.result['peaks'][key]
                    view.plot((x,y)[i],z,'o',mec=color,mfc='none')
                    if i==0:
                        ax.scatter(x,y,z,color=color)
        self.canvas.draw_idle()

    def zoom(self, event):
        if event.inaxes in (self.xz,self.yz):
            view = event.inaxes
            factor = .7 if event.step>0 else 1/.7
            for center,bounds,setter in ((event.xdata,view.get_xlim(),view.set_xlim),
                                         (event.ydata,view.get_ylim(),view.set_ylim)):
                setter(center+(np.asarray(bounds)-center)*factor)
            self.canvas.draw_idle()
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
        ox,oy = p.pixel_to_xy[:2,2]
        extent = (ox-dx/2,ox+(w-.5)*dx,oy-dy/2,oy+(h-.5)*dy)
        if reset:
            x,y,_ = m @ [[extent[0],extent[1]]*2,[extent[2]]*2+[extent[3]]*2,[1]*4]
            ax.set_xlim(x.min(),x.max())
            ax.set_ylim(y.min(),y.max())
        ax.set(xlabel='X (mm)', ylabel='Y (mm)', title='Z (µm) · Max / Min')
        trans = Affine2D(m)+ax.transData
        l,r,b,t = p.window(m,(*ax.get_xlim(),*ax.get_ylim()))
        self.displayed = 0
        if r>l and t>b:
            step = max(1,int(np.ceil(max(r-l,t-b)/1200)))
            patch = p.raw[b:t:step,l:r:step].astype(float)*(sign*p.z_scale_to_mm*1000)
            self.displayed = int(np.isfinite(patch).sum())
            x0,y0 = ox+(l-step/2)*dx,oy+(b-step/2)*dy
            bounds = (x0,x0+patch.shape[1]*dx*step,y0,y0+patch.shape[0]*dy*step)
            opts = dict(origin='lower',transform=trans,interpolation='nearest')
            if self.overlay.isChecked():
                ax.imshow(self.image,extent=p.overlay.base_extent if p.overlay else extent,**opts)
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
        if self.host.matrix_panel is self:
            self.status()
        self.canvas.draw_idle()


