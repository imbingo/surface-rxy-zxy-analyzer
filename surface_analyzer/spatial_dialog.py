"""Modal measurement preview. No host changes until explicit acceptance."""
import csv
from concurrent.futures import ThreadPoolExecutor
from threading import Event
import numpy as np
from PyQt6 import QtCore as Q, QtWidgets as W
from matplotlib.backends.backend_qtagg import NavigationToolbar2QT
from matplotlib import colormaps
from .theme import ThemedFigureCanvas as FigureCanvasQTAgg, is_dark
from .widgets import NoWheelComboBox, NoWheelDoubleSpinBox
from matplotlib.figure import Figure
from matplotlib import font_manager
from .spatial_evaluation import FACTOR, PRESETS, cutoff, span, prepare
from .format_extensions import ReadContext


class PlotTools(NavigationToolbar2QT):
    toolitems = (('复位','复位视图','home','home'),
                 ('平移','拖动平移','move','pan'),
                 ('缩放','框选缩放','zoom_to_rect','zoom'))


def cell(value):
    item = W.QTableWidgetItem(value)
    item.setTextAlignment(Q.Qt.AlignmentFlag.AlignRight | Q.Qt.AlignmentFlag.AlignVCenter)
    return item


def finite_peak(data):
    valid = data[np.isfinite(data)]
    return float(np.max(np.abs(valid))) if valid.size else 0.


def combo(items):
    box = NoWheelComboBox()
    box.addItems(items)
    return box


def number(value, upper=5000):
    box = NoWheelDoubleSpinBox()
    box.setDecimals(4)
    box.setSingleStep(.05)
    box.setRange(.0001,upper)
    box.setValue(value)
    return box


class Evaluation(W.QDialog):
    def __init__(self, host, surface):
        super().__init__(host)
        self.surface = surface
        self.results = {}
        self.setWindowTitle('空间滤波评估 · 原始矩阵 · 仅预览')
        screen = (host or self).screen() or W.QApplication.primaryScreen()
        area = screen.availableGeometry() if screen else Q.QRect(0,0,1300,850)
        self.resize(max(760,min(1260,area.width()-32)),max(520,min(790,area.height()-56)))
        fonts = {f.name for f in font_manager.fontManager.ttflist}
        self.title_font = next((f for f in ('Microsoft YaHei UI','Microsoft YaHei',
            'Noto Sans CJK SC','Noto Sans CJK JP','SimHei') if f in fonts),None)
        layout = W.QVBoxLayout(self)
        self.mode = combo(['固定波长','按尺寸','按振幅保留率'])
        self.fixed = number(.25)
        self.area = combo(['全幅','ROI 包围盒'])
        self.axis = combo(['X','Y','长边','短边'])
        self.divisor = combo(['L/8','L/10','L/20'])
        self.feature = number(1)
        self.percent = number(95,99.99)
        self.percent.setDecimals(2)
        self.percent.setRange(.01,99.99)
        self.percent.setSingleStep(1)
        self.percent.setSuffix(' %')
        self.add = W.QPushButton('添加对比')
        self.add.clicked.connect(self.add_row)
        self.hint = W.QLabel()
        panel = W.QFrame()
        panel.setObjectName('cutoffPanel')
        panel.setStyleSheet('QFrame#cutoffPanel {border: 1px solid rgba(128,128,128,75); border-radius: 7px;}')
        layout.addWidget(panel)
        controls = W.QHBoxLayout(panel)
        controls.setContentsMargins(8,4,8,4)
        controls.setSpacing(8)
        controls.addWidget(self.mode)
        self.parameters = W.QStackedWidget()
        controls.addWidget(self.parameters)
        for items in [('截止波长 (mm)', self.fixed), (self.area,self.axis,self.divisor),
                      ('最小波长 (mm)',self.feature,'目标保留',self.percent)]:
            page = W.QWidget()
            line = W.QHBoxLayout(page)
            line.setContentsMargins(0,0,0,0)
            for item in items:
                line.addWidget(W.QLabel(item) if isinstance(item,str) else item)
                if isinstance(item,W.QComboBox):
                    item.currentIndexChanged.connect(self.refresh)
                elif isinstance(item,W.QDoubleSpinBox):
                    item.valueChanged.connect(self.refresh)
            line.addStretch()
            self.parameters.addWidget(page)
        self.mode.currentIndexChanged.connect(self.parameters.setCurrentIndex)
        self.mode.currentIndexChanged.connect(self.refresh)
        controls.addWidget(self.add)
        controls.addStretch()
        self.pending = W.QLabel()
        self.pending.setObjectName('mutedNote')
        controls.addWidget(self.pending)
        self.hint.setObjectName('mutedNote')
        self.hint.setWordWrap(True)
        layout.addWidget(self.hint)
        self.canvas = FigureCanvasQTAgg(Figure(layout='constrained'))
        self.canvas.setMinimumSize(400,180)
        self.toolbar = PlotTools(self.canvas,self,coordinates=False)
        layout.addWidget(self.toolbar)
        layout.addWidget(self.canvas,3)
        self.motion_id = self.canvas.mpl_connect('motion_notify_event',self.query)
        self.info = W.QLabel('前两图共用色阶 · 差值以零为中心 · 坐标为原始网格局部距离')
        self.info.setObjectName('mutedNote')
        self.info.setAlignment(Q.Qt.AlignmentFlag.AlignRight | Q.Qt.AlignmentFlag.AlignVCenter)
        self.info.setSizePolicy(W.QSizePolicy.Policy.Expanding,W.QSizePolicy.Policy.Fixed)
        self.toolbar.addWidget(self.info)
        lower = W.QHBoxLayout()
        layout.addLayout(lower,2)
        self.table = W.QTableWidget(0,8)
        self.table.setHorizontalHeaderLabels(['截止 mm','PV µm','RMS µm','Sp µm','Sv µm','ΔPV','ΔRMS','理论保留'])
        for col, tip in enumerate((
            '截止波长 λc（mm），理论振幅保留 50%。σ = λc √(ln 2 / 2) / π。',
            '当前有效区域最佳拟合平面法向残差的极差（µm）。',
            '最佳拟合平面法向残差的均方根（µm）。',
            '最高峰 Sp = 最大法向残差（µm）。',
            '最深谷 Sv = −最小法向残差（µm）。Sp + Sv = PV。',
        )):
            self.table.horizontalHeaderItem(col).setToolTip(tip)
        self.table.horizontalHeader().setSectionResizeMode(W.QHeaderView.ResizeMode.Stretch)
        self.table.setAlternatingRowColors(True)
        self.table.setSelectionBehavior(W.QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(W.QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setEditTriggers(W.QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.currentCellChanged.connect(self.plot)
        lower.addWidget(self.table,2)
        self.chart = FigureCanvasQTAgg(Figure(layout='constrained'))
        self.chart.setMinimumSize(220,130)
        lower.addWidget(self.chart,1)
        self.toggle = W.QPushButton('查看变化曲线')
        self.toggle.setCheckable(True)
        self.toggle.toggled.connect(self.adapt)
        self.table.verticalHeader().setDefaultSectionSize(25)
        note = W.QLabel('L/8 仅供参考 · 空孔不补点，孔两侧可能互相影响 · 各档指标独立拟合平面')
        note.setObjectName('mutedNote')
        note.setWordWrap(True)
        layout.addWidget(note)
        line = W.QHBoxLayout()
        layout.addLayout(line)
        self.skipped = W.QLabel()
        self.skipped.setWordWrap(True)
        self.skipped.hide()
        layout.addWidget(self.skipped)
        self.status = W.QLabel()
        self.status.setWordWrap(True)
        line.addWidget(self.status,1)
        line.addWidget(self.toggle)
        self.export = W.QPushButton('导出 CSV')
        self.export.clicked.connect(self.save)
        self.apply = W.QPushButton('应用到主控副本' if surface.copy_only else '应用到主控')
        self.apply.setObjectName('accentBtn')
        self.apply.clicked.connect(self.accept)
        close = W.QPushButton('关闭')
        close.clicked.connect(self.reject)
        for btn in (self.export,self.apply,close):
            line.addWidget(btn)
        for btn in self.findChildren(W.QPushButton):
            btn.setAutoDefault(False)
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.cancel = Event()
        self.finished.connect(self.stop)
        self.timer = Q.QTimer(self)
        self.timer.timeout.connect(self.poll)
        self.refresh()
        self.start([0,.25,*PRESETS,self.reference],.25)

    def resizeEvent(self,event):
        super().resizeEvent(event)
        if hasattr(self,'toggle'):
            self.adapt()

    def adapt(self):
        compact = self.width() < 1170
        chart_only = compact and self.toggle.isChecked()
        self.toggle.setVisible(compact)
        self.toggle.setText('返回对比表' if chart_only else '查看变化曲线')
        self.table.setVisible(not chart_only)
        self.chart.setVisible(not compact or chart_only)

    def closeEvent(self,event):
        self.stop()
        super().closeEvent(event)

    def stop(self):
        if self.cancel.is_set():
            return
        self.canvas.mpl_disconnect(self.motion_id)
        self.timer.stop()
        self.cancel.set()
        self.pool.shutdown(wait=False,cancel_futures=True)

    def refresh(self):
        s = self.surface
        axis = self.axis.currentIndex()
        self.reference = round(max(s.field)/8,6)
        size = span(*(s.size if self.area.currentIndex() else s.field),axis)
        self.choice = round(cutoff(self.mode.currentIndex(), self.fixed.value(), size,
            (8,10,20)[self.divisor.currentIndex()],self.feature.value(),self.percent.value()),6)
        length = f'  ·  L = {size:.6g} mm' if self.mode.currentIndex()==1 else ''
        self.pending.setText(f'待添加 λc {self.choice:g} mm')
        self.hint.setText(f'间距 {s.pitch[0]*1000:.2f} × {s.pitch[1]*1000:.2f} µm  ·  {len(s.z):,} 点  ·  全幅长边 L/8 = {self.reference:g} mm{length}')
        for i,w in enumerate(getattr(self,'keys',[])):
            self.retention(i,w)

    def retention(self,i,w):
        value = 100*2**(-(w/self.feature.value())**2)
        item = cell(f'{value:.2f}%'+(' ↓' if value<self.percent.value() else ''))
        item.setToolTip(f'最小波长 {self.feature.value():g} mm · 目标 {self.percent.value():g}%')
        self.table.setItem(i,7,item)

    def add_row(self):
        if self.choice <= 0:
            self.skipped.show()
            self.skipped.setText('截止波长过小，请调整输入。')
            return
        self.start([self.choice],self.choice)

    def start(self,values,target):
        self.target = target
        self.queue = [v for v in dict.fromkeys(values) if v not in self.results]
        self.errors = []
        self.future = None
        self.add.setEnabled(False)
        self.apply.setEnabled(False)
        self.export.setEnabled(False)
        self.timer.start(40)

    def poll(self):
        if self.future is not None:
            if not self.future.done():
                return
            try:
                self.results[self.current] = self.future.result()
            except Exception as e:
                self.errors.append(f'{self.current:g} mm · {e}')
                if not self.current:
                    self.queue.clear()
        if self.queue:
            self.current = self.queue.pop(0)
            self.status.setText(f'计算中 · {self.current:g} mm')
            self.future = self.pool.submit(self.surface.evaluate,self.current,self.cancel)
            return
        self.timer.stop()
        self.add.setEnabled(True)
        self.skipped.setText(f'跳过 {len(self.errors)} 档 · {self.errors[0]}' if self.errors else '')
        self.skipped.setVisible(bool(self.errors))
        self.skipped.setToolTip('\n'.join(self.errors))
        self.status.clear()
        self.status.setToolTip('\n'.join(self.errors))
        if not self.results:
            return
        self.keys = sorted(self.results)
        self.export.setEnabled(True)
        self.table.blockSignals(True)
        self.table.setRowCount(len(self.keys))
        base = self.results[0][0]
        deltas = []
        for i,w in enumerate(self.keys):
            metrics = self.results[w][0]
            change = [100*(a/b-1) if b>1e-12 else np.nan for a,b in zip(metrics[:2],base)]
            deltas.append(change)
            fields = [f'{w:g}' if w else '原始',*(f'{v:.5g}' for v in metrics),
                      *(f'{v:+.2f}%' if np.isfinite(v) else '—' for v in change)]
            for j,value in enumerate(fields):
                self.table.setItem(i,j,cell(value))
            self.table.setVerticalHeaderItem(i,W.QTableWidgetItem('L/8' if w==self.reference else str(i+1)))
            self.retention(i,w)
        self.table.blockSignals(False)
        self.chart.figure.clear()
        ax = self.chart.figure.subplots()
        ax.plot(self.keys,deltas,'.-')
        ax.legend(['PV','RMS'])
        ax.set(xlabel='λc (mm)',ylabel='Δ (%)')
        ax.grid(alpha=.25)
        self.marker = ax.axvline(0,color='#808080',ls='--')
        self.chart.draw_idle()
        choice = self.target if self.target in self.results else getattr(self, 'selected', 0)
        self.table.selectRow(self.keys.index(choice))
        self.plot()

    def plot(self,*args):
        i = self.table.currentRow()
        if i<0:
            return
        self.selected = self.keys[i]
        self.marker.set_xdata([self.selected]*2)
        self.chart.draw_idle()
        if not self.timer.isActive():
            pv,rms,*_ = self.results[self.selected][0]
            self.status.setText(f'λc {self.selected:g} mm · PV {pv:.4g} µm · RMS {rms:.4g} µm')
        self.apply.setEnabled(not self.timer.isActive() and not (self.surface.copy_only and not self.selected))
        self.apply.setText(('应用到主控副本' if self.surface.copy_only else '应用到主控') if self.selected else '关闭主控滤波')
        a = self.results[0][1]
        b = self.results[self.selected][1]
        self.images = (a,b,(a-b)*1000)
        fig = self.canvas.figure
        fig.clear()
        self.axes = fig.subplots(1,3,sharex=True,sharey=True)
        limit = max(finite_peak(a),finite_peak(b),1e-9)
        x,y = self.surface.size
        for ax,data,title in zip(self.axes,self.images,['原始面型 (µm)',f'低通 {self.selected:g} mm (µm)','被滤除分量 (nm)']):
            diff = ax is self.axes[2]
            cap = max(finite_peak(data),1e-9) if diff else limit
            if diff and not self.selected:
                ax.set_axis_off()
                ax.text(.5,.5,'未滤波，差值为零' if self.title_font else 'No filter applied',
                        transform=ax.transAxes,ha='center',va='center',
                        fontfamily=self.title_font, color='#909098')
                continue
            cmap = colormaps['RdBu_r' if diff else 'turbo'].copy()
            cmap.set_bad('#34343a' if is_dark() else '#dde3ea')
            im = ax.imshow(data,origin='lower',extent=(0,x,0,y),cmap=cmap,
                           vmin=-cap,vmax=cap,interpolation='nearest')
            if self.title_font:
                ax.set_title(title,fontfamily=self.title_font,fontsize=10)
            else:
                ax.set_title(('Original (µm)',f'Low-pass {self.selected:g} mm (µm)',
                              'Difference (nm)')[list(self.axes).index(ax)],fontsize=10)
            ax.set_xlabel('mm')
            fig.colorbar(im,ax=ax,orientation='horizontal',fraction=.07)
        self.toolbar.update()
        self.canvas.draw_idle()

    def query(self,event):
        if event.inaxes is None or event.inaxes not in getattr(self,'axes',[]):
            return
        x,y = self.surface.size
        h,w = self.images[0].shape
        u,v = event.xdata,event.ydata
        if u is None or v is None or not (0 <= u < x and 0 <= v < y):
            self.info.setText('网格范围外')
            return
        i,j = int(v/y*h),int(u/x*w)
        if not (0 <= i < h and 0 <= j < w):
            self.info.setText('网格范围外')
            return
        a,b,d = (m[i,j] for m in self.images)
        self.info.setText(f'网格预览 · 原始 {a:.5g} µm   低通 {b:.5g} µm   差值 {d:.5g} nm' if np.isfinite(a) else '无效区域')

    def save(self):
        path,_ = W.QFileDialog.getSaveFileName(self,'导出对比','空间滤波.csv','CSV (*.csv)')
        if path:
            try:
                with open(path,'w',encoding='utf-8-sig',newline='') as f:
                    writer = csv.writer(f)
                    writer.writerow(['最小波长 mm',self.feature.value(),'目标 %',self.percent.value(),'全幅 L/8 mm',self.reference])
                    writer.writerow([self.table.horizontalHeaderItem(j).text() for j in range(8)])
                    for i in range(len(self.keys)):
                        writer.writerow([self.table.item(i,j).text() for j in range(8)])
            except OSError as e:
                W.QMessageBox.warning(self,'导出失败',str(e))


def open_evaluation(host):
    try:
        read = prepare(host)
    except Exception as e:
        W.QMessageBox.warning(host,'空间滤波评估',str(e))
        return

    revision = (host._df_version, host._analysis_revision, getattr(host,'matrix_panel',None))
    def display(surface):
        if host._window_destroyed or host._closing_after_task:
            return
        if revision != (host._df_version, host._analysis_revision, getattr(host,'matrix_panel',None)):
            host._show_status('数据已改变，请重新评估。',5000)
            return
        if host._task_thread is not None:
            Q.QTimer.singleShot(30,lambda: display(surface))
            return
        dialog = Evaluation(host,surface)
        accepted = dialog.exec()
        dialog.deleteLater()
        if not accepted or host._closing_after_task:
            return
        target = host
        if surface.copy_only:
            target = type(host)(settings=host.settings)
            target.setAttribute(Q.Qt.WidgetAttribute.WA_DeleteOnClose)
            target.setParent(host,Q.Qt.WindowType.Window)
            target.load_memory_result(surface.x,surface.y,surface.z,name='全分辨率 ROI · '+host.current_source_name,
                                      metadata={'result_type':'空间滤波 ROI'})
            target.df_raw['_matrix_row'] = surface.row
            target.df_raw['_matrix_col'] = surface.col
            target.show()
        with Q.QSignalBlocker(target.spin_gaussian_sigma), Q.QSignalBlocker(target.cb_filter):
            if dialog.selected:
                target.spin_gaussian_sigma.setValue(dialog.selected*FACTOR)
                target.sync_cutoff()
            target.cb_filter.setCurrentIndex(4 if dialog.selected else 0)
        target._on_filter_mode_changed()

    host._run_background_task('读取空间滤波评估区域',lambda progress,cancel: read(ReadContext(progress,cancel)),
                              lambda result: Q.QTimer.singleShot(0,lambda: display(result)))
