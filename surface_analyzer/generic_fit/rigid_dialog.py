"""Two immutable measurement snapshots, one cancellable worker per modal session."""
from concurrent.futures import ThreadPoolExecutor, CancelledError
from threading import Event
import numpy as np
from PyQt6 import QtWidgets as W, QtCore as C
from matplotlib.figure import Figure
from surface_analyzer.widgets import NoWheelDoubleSpinBox
from surface_analyzer.theme import ThemedFigureCanvas
from .rigid import move, rotation, translation, repivot, level, plane, compare
from .rigid_solver import propose_alignment, NAMES
from .surface_math import frame_info, MAX_NODES, eligible
from .alignment import Feature
from .multisurface import prepare


def midpoint(p):
    return .5*p.min(0)+.5*p.max(0)


def describe(report):
    def fmt(x):
        return '—' if x is None else f'{x:.5g}'
    def values(xs):
        return ' / '.join(map(fmt,xs))
    def metrics(r):
        return 'RMS、PV、P97/2 (µm)  '+values([r.get(k) for k in ('rms_um','pv_um','p97_half_um')])
    rows = ['ΔZ = B′ − A · 仅双向唯一实测点 · 小覆盖率和倾斜可能影响相关性']
    for title,r in [('进入时',report['before']),('当前',report['after'])]:
        if 'warning' in r:
            rows.append(title+' · '+r['warning'])
            continue
        rows.extend([f"{title} · {r['n']} 对 · 覆盖 A/B (%) "+values(np.array(r['coverage'])*100)
                     +' · 包络重叠 (%) '+values(r['overlap']*100),metrics(r),
                     '原始 r/k  '+values([r['r_raw'],r['k_raw']])+' · 同减 A 平面 r/k  '+values([r['r_form'],r['k_form']]),
                     'XY 中位/P95/最大 (µm)  '+values(r.get('xy_um',[]))+' · 局部坡度假设误差上界 (µm) '+fmt(r.get('bound_um'))])
        if r['k_raw'] is not None and r['k_raw']<0:
            rows.append('负相关，请核对 Z 朝向。')
    if report['common']:
        x,y = report['common']
        rows.extend([f"共同 A 索引 {x['n']} 对",metrics(x),metrics(y)])
    else:
        rows.append('共同 A 点不足 3 个，不能比较改善。')
    return '\n'.join(rows)


class Axis(W.QLabel):
    reset = C.pyqtSignal()

    def mouseDoubleClickEvent(self,event):
        self.reset.emit()


class Dialog(W.QDialog):
    def __init__(self,parent,names,points):
        super().__init__(parent)
        self.setWindowTitle('双面刚体对齐')
        self.resize(870,520)
        self.points = points
        self.names = names
        self.order = [0,1]
        self.cache = {}
        self.executor = ThreadPoolExecutor(max_workers=1)
        self.stop = Event()
        self.future = None
        self.diag = None
        self.pose = np.zeros(6)
        self.pivot = midpoint(points[1])
        self.draw = C.QTimer(self)
        self.draw.setSingleShot(True)
        self.draw.timeout.connect(self.preview)
        self.delay = C.QTimer(self)
        self.delay.setSingleShot(True)
        self.delay.timeout.connect(self.calculate)
        self.poll = C.QTimer(self)
        self.poll.timeout.connect(self.receive)
        self.poll.start(40)
        outer = W.QVBoxLayout(self)
        body = W.QHBoxLayout()
        outer.addLayout(body,1)
        scroll = W.QScrollArea()
        scroll.setWidgetResizable(True)
        controls = W.QWidget()
        scroll.setWidget(controls)
        body.addWidget(scroll,6)
        left = W.QVBoxLayout(controls)
        def row(*items):
            layout = W.QHBoxLayout()
            layout.setSpacing(5)
            for w in items:
                layout.addWidget(w)
            left.addLayout(layout)
        def button(text,fn):
            b = W.QPushButton(text)
            b.setAutoDefault(False)
            b.clicked.connect(lambda:fn())
            return b
        self.source = W.QLabel()
        self.source.setWordWrap(True)
        self.source.setMinimumWidth(100)
        self.source.setTextFormat(C.Qt.TextFormat.PlainText)
        row(self.source,button('交换 A/B',self.swap))
        self.origin = W.QCheckBox('绕当前系原点')
        self.origin.clicked.connect(self.center)
        self.fine = W.QCheckBox('微调')
        self.fine.toggled.connect(self.sync)
        row(self.origin,self.fine,button('姿态归零',lambda:self.apply(np.zeros(6))))
        self.inputs,self.sliders,self.locks = [],[],[]
        self.anchor = self.pose.copy()
        for i,label in enumerate(NAMES):
            name = Axis(label)
            name.setToolTip('双击此轴归零')
            name.reset.connect(lambda i=i:self.change(i,0))
            lock = W.QCheckBox('锁')
            field = NoWheelDoubleSpinBox()
            field.setDecimals(9)
            field.setRange(-1e10,1e10)
            field.setKeyboardTracking(False)
            field.setSuffix(' mm' if i<3 else '°')
            field.setMinimumWidth(170)
            field.setSizePolicy(W.QSizePolicy.Policy.Minimum,W.QSizePolicy.Policy.Fixed)
            slider = W.QSlider(C.Qt.Orientation.Horizontal)
            slider.setRange(-10000,10000)
            slider.setMinimumWidth(65)
            self.inputs.append(field)
            self.sliders.append(slider)
            self.locks.append(lock)
            field.valueChanged.connect(lambda v,i=i:self.change(i,v))
            slider.valueChanged.connect(lambda v,i=i:self.change(i,self.anchor[i]+v*self.span(i)/10000,True))
            slider.sliderReleased.connect(self.sync)
            slider.sliderReleased.connect(lambda:self.delay.start(0))
            lock.toggled.connect(field.setDisabled)
            lock.toggled.connect(slider.setDisabled)
            lock.toggled.connect(self.changed)
            row(name,slider,field,lock)
        self.level_btn = button('法向调平',lambda:self.calculate('level'))
        row(button('包络中心对齐',self.align_center),self.level_btn)
        self.six = W.QCheckBox('开放六轴')
        self.six.toggled.connect(self.changed)
        self.noise = NoWheelDoubleSpinBox()
        self.noise.setDecimals(5)
        self.noise.setSuffix(' µm')
        self.noise.setSpecialValueText('未知')
        self.noise.valueChanged.connect(self.changed)
        row(self.six,W.QLabel('合成法向噪声'),self.noise,button('局部求解',lambda:self.calculate('solve')))
        self.six.setToolTip('默认仅 ΔZ、Rx、Ry，勾选后开放全部未锁定轴')
        self.tol = NoWheelDoubleSpinBox()
        self.tol.setDecimals(7)
        self.tol.setRange(0,1e8)
        self.tol.setSpecialValueText('严格')
        self.tol.valueChanged.connect(lambda:self.changed(keep=True))
        self.suggest = button('建议',lambda:self.tol.setValue(self.suggestion))
        row(W.QLabel('XY 容差 (µm)'),self.tol,self.suggest)
        left.addStretch()
        scroll.setMinimumWidth(controls.minimumSizeHint().width()+scroll.verticalScrollBar().sizeHint().width()+6)
        right = W.QVBoxLayout()
        body.addLayout(right,5)
        self.plot = ThemedFigureCanvas(Figure())
        self.plot.setMinimumSize(160,120)
        self.plot.setSizePolicy(W.QSizePolicy.Policy.Ignored,W.QSizePolicy.Policy.Ignored)
        self.ax = self.plot.figure.add_subplot(projection='3d')
        right.addWidget(self.plot,3)
        self.info = W.QPlainTextEdit()
        self.info.setReadOnly(True)
        right.addWidget(self.info,2)
        bottom = W.QHBoxLayout()
        self.confirm = W.QCheckBox('已核对坐标、单位及 Z 朝向')
        self.save = button('新建绝对面',self.accept)
        self.save.setObjectName('accentBtn')
        bottom.addWidget(self.confirm)
        bottom.addStretch()
        for w in (button('取消',self.reject),self.save):
            w.setSizePolicy(W.QSizePolicy.Policy.Fixed,W.QSizePolicy.Policy.Fixed)
            bottom.addWidget(w)
        outer.addLayout(bottom)
        self.confirm.toggled.connect(self.enable)
        self.finished.connect(self.shutdown)
        self.changed()

    def shutdown(self):
        self.stop.set()
        for timer in (self.delay,self.poll,self.draw):
            timer.stop()
        self.executor.shutdown(wait=False,cancel_futures=True)
        self.cache = {}

    def enable(self):
        self.save.setEnabled(self.future is None and self.report is not None and self.confirm.isChecked())

    def locked(self):
        return np.array([x.isChecked() for x in self.locks])

    def span(self,i):
        return (1 if i<3 else 2) if self.fine.isChecked() else (50 if i<3 else 180)

    def sync(self):
        self.anchor = self.pose.copy()
        for slider in self.sliders:
            with C.QSignalBlocker(slider):
                slider.setValue(0)

    def change(self,i,v,drag=False):
        if not self.locks[i].isChecked():
            self.pose[i] = v
            with C.QSignalBlocker(self.inputs[i]):
                self.inputs[i].setValue(v)
            if not drag:
                self.sync()
            self.changed()

    def apply(self,p,diag=None):
        self.pose = np.where(self.locked(),self.pose,p)
        for f,v in zip(self.inputs,self.pose):
            with C.QSignalBlocker(f):
                f.setValue(v)
        self.sync()
        self.diag = diag
        self.changed(keep=True)

    def swap(self):
        if self.locked().any() or self.pose.any():
            self.info.setPlainText('请先解除锁定并归零，再交换基准。')
            return
        self.order.reverse()
        self.cache = {}
        self.confirm.setChecked(False)
        self.pivot = np.zeros(3) if self.origin.isChecked() else midpoint(self.points[self.order[1]])
        self.changed()

    def center(self,origin):
        p = np.zeros(3) if origin else midpoint(self.points[self.order[1]])
        try:
            pose = repivot(self.pose,self.pivot,p,self.locked())
        except ValueError as exc:
            self.origin.setChecked(not origin)
            self.info.setPlainText(str(exc))
            return
        self.pivot = p
        self.apply(pose)

    def align_center(self):
        a,b = [self.points[i] for i in self.order]
        p = self.pose.copy()
        p[:3] += midpoint(a)-move(midpoint(b),p,self.pivot)
        self.apply(p)

    def changed(self,*_,keep=False):
        self.stop.set()
        self.error = None
        self.report = None
        self.enable()
        self.suggest.setEnabled(False)
        self.level_btn.setEnabled(not self.locked()[3:5].all())
        if not keep:
            self.diag = None
        self.source.setText('A 固定 · '+self.names[self.order[0]]+'\nB 移动 · '+self.names[self.order[1]])
        self.info.setPlainText('更新中…')
        if not self.draw.isActive():
            self.draw.start(30)
        self.delay.start(180)

    def preview(self):
        ax = self.ax
        angles = ax.elev,ax.azim
        ax.clear()
        for k,i in enumerate(self.order):
            pts = self.points[i]
            small = pts[np.linspace(0,len(pts)-1,min(2500,len(pts)),dtype=int)]
            if k:
                small = move(small,self.pose,self.pivot)
            ax.scatter(*small.T,s=2,label='AB'[k])
        ax.legend(loc='upper left')
        ax.view_init(*angles)
        ax.set_box_aspect((1.5,1,.7),zoom=.8)
        self.plot.draw_idle()

    def calculate(self,action='measure'):
        self.delay.stop()
        if any(s.isSliderDown() for s in self.sliders):
            return
        self.stop.set()
        self.stop = stop = Event()
        if action=='measure':
            self.report = None
        self.save.setEnabled(False)
        self.suggest.setEnabled(False)
        self.info.setPlainText('正在计算…')
        a,b = [self.points[i] for i in self.order]
        pose,pivot,locks = self.pose.copy(),self.pivot,self.locked()
        mode,noise,tol = 6 if self.six.isChecked() else 3,self.noise.value(),self.tol.value()
        cache = self.cache
        def check():
            if stop.is_set():
                raise CancelledError()
        def work():
            check()
            if action=='level':
                return level(plane(a)[1],plane(b)[1],pose,locks),None
            if action=='solve':
                return propose_alignment(a,b,pose,~locks,mode,check,pivot,cache,noise)
            return compare(a,b,move(b,pose,pivot),tol,check,cache)
        self.action = action
        self.future = self.executor.submit(work)

    def receive(self):
        if self.future is None or not self.future.done() or self.stop.is_set():
            return
        future,self.future = self.future,None
        try:
            result = future.result()
        except Exception as exc:
            if self.action=='measure':
                self.info.setPlainText(str(exc))
                return
            self.error = str(exc)
            if self.report is None:
                self.calculate()
                return
            result = self.report
        if isinstance(result,tuple):
            self.apply(*result)
            return
        self.report = result
        self.suggestion = result['after']['suggest_um']
        self.suggest.setEnabled(bool(self.suggestion))
        self.suggest.setText(f'采用 {self.suggestion:.4g}' if self.suggestion else '无建议')
        text = '绕中心位移 d 见左侧 · 等效 t (mm) '+str(translation(self.pose,self.pivot).round(6))
        if self.diag:
            d = self.diag['scales'][0]
            text += f"\nκ {d['condition']:.3g} · 弱轴 "+'/'.join(d['weak_axes'])+' · 局部 SE (mm/°) '+(
                '残差低于数值底，SE 不适用' if d['se'] is None else
                '、'.join(f'{name} {value:.4g}' for name,value in zip(d['free'],d['se'])))
        if self.report['after'].get('n',0)==0:
            text += '\n无可评价配对。可检查姿态和 XY 容差，保存仅生成移动后的面。'
        if self.error:
            text = self.error+'\n'+text
            self.error = None
        self.info.setPlainText(text+'\n'+describe(result))
        self.enable()


def aligned_record(records,meta,check):
    frame = meta['frame']
    basis = np.asarray(frame['basis'])
    source = records[1]['snapshot']
    local = (source['xyz']-frame['origin'])@basis.T
    check()
    xyz = (local@np.asarray(meta['R']).T+meta['t'])@basis+frame['origin']
    if not np.isfinite(xyz).all():
        raise ValueError('对齐后坐标超出数值范围')
    feature = Feature('测点集',records[0]['snapshot']['frame_id'],xyz.mean(0),
                      preview=xyz[np.linspace(0,len(xyz)-1,min(2500,len(xyz)),dtype=int)])
    snap = dict(xyz=xyz,frame_id=feature.frame_id,source_path='',
                point_indices=source['point_indices'].copy(),filter={},roi={},transform_pipeline=(),
                import_info=dict(selection_processed=True,sampled=meta['sources'][1]['sampled']),
                manual_deletion={'deleted_point_indices':np.array([],int)})
    from uuid import uuid4
    from .support_domain import topology
    inverse = np.eye(4)
    inverse[:3,:3] = basis.T@np.asarray(meta['R']).T@basis
    origin = np.asarray(frame['origin'])
    inverse[:3,3] = origin-inverse[:3,:3]@origin-basis.T@np.asarray(meta['R']).T@meta['t']
    snap.update(topology(source,slice(None),inverse),source_id=uuid4().hex,
                quantity_kind='absolute_surface',unit='mm',generation_frame=frame,
                direction=basis[2].copy())
    scope = f"刚体对齐 · {len(xyz)} 点"+(' · 抽样' if snap['import_info']['sampled'] else '')
    return dict(snapshot=snap,geometry=feature,rigid_alignment=meta,scope=scope,
                surface=prepare(xyz,check),quality=None,fit=None)


def open_rigid(module):
    from surface_analyzer.workers import TaskCancelled
    names = module.selected()
    records = [module.records[n] for n in names]
    if len(names)!=2 or not all(map(eligible,records)):
        return module.message('请勾选两个绝对测量面。')
    frame = frame_info(module)
    points = []
    snapshots = []
    sources = []
    for name,r in zip(names,records):
        s = r['snapshot']
        snapshots.append(s)
        xyz = s['xyz']
        if not 3<=len(xyz)<=MAX_NODES or not np.isfinite(xyz).all():
            return module.message('每面需 3 至 100 万个有限测点，请限制 ROI。')
        points.append((xyz-frame['origin'])@np.asarray(frame['basis']).T)
        sources.append(dict(name=name,source_id=s.get('source_id'),frame_id=s['frame_id'],source=s.get('source_path',''),
                            sampled=bool(s['import_info'].get('sampled')),count=len(xyz),
                            pipeline=s.get('transform_pipeline'),indices=s['point_indices'],
                            upstream=r.get('rigid_alignment')))
    dialog = Dialog(module.math_button,names,points)
    dialog.setWindowTitle('双面刚体对齐 · '+frame['name']+(' · 含抽样' if any(s['sampled'] for s in sources) else ''))
    try:
        if not dialog.exec() or dialog.report is None or not dialog.confirm.isChecked():
            return
        p,c = dialog.pose,dialog.pivot
        meta = dict(quantity_kind='absolute_surface',frame=frame,unit='mm',angle_unit='deg',
                    sources=[sources[i] for i in dialog.order],R=rotation(p),t=translation(p,c),
                    p=c,d=p[:3],angles=p[3:],locks=dialog.locked(),mode=6 if dialog.six.isChecked() else 3,
                    noise_um=dialog.noise.value(),xy_um=dialog.tol.value(),diagnostics=dialog.diag,
                    evaluation=dialog.report,limits=dict(condition=1000,se_mm=.02,se_deg=.03,ry_deg=85))
        ordered = [records[i] for i in dialog.order]
    finally:
        dialog.shutdown()
        dialog.deleteLater()

    def current():
        return (names==module.selected() and frame_info(module)==frame and
                all(module.records.get(n) is r and r['snapshot'] is s and eligible(r)
                    for n,r,s in zip(names,records,snapshots)))

    def work(progress,cancel):
        def check():
            if cancel.is_set():
                raise TaskCancelled()
        check()
        return aligned_record(ordered,meta,check)

    def accept(record):
        if not current():
            return module.message('来源或坐标系已变，已丢弃对齐结果。')
        key = module.unique_name('刚体对齐 · '+meta['sources'][1]['name'],'')
        module.records[key] = record
        module.refresh(select=key)
        module.message(record['scope'])
    if current():
        module.host.run_task('新建对齐面',work,accept,on_error=module.message)
    else:
        module.message('来源或坐标系已变，请重新对齐。')
