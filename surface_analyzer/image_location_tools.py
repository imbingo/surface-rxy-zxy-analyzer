"""Compact ROI-page adapter for optical region recognition and dual Mark pose."""
from copy import deepcopy
import time
import numpy as np
from PyQt6.QtCore import Qt,QRect
from PyQt6.QtWidgets import QWidget,QVBoxLayout,QHBoxLayout,QFormLayout,QLabel,QPushButton,QCheckBox,QTabWidget,QToolButton,QSizePolicy
from matplotlib.collections import LineCollection
from matplotlib.patches import Rectangle,Circle
from .widgets import NoWheelComboBox,NoWheelDoubleSpinBox
from .optical_overlay import alignment_affine
from .image_location_recipe import ALIGN_KEYS,has_operations
from .image_recognition import (native_image,detect_region,detect_circle,solve_marks,
    encode_mark,decode_mark,validate_bounds,region_point_mask,isolated_recognition)


class _ImageResultLabel(QLabel):
    """Keep wrapped results readable inside the scrollable tab on all Qt styles."""
    def __init__(self,text):
        super().__init__(text)
        self.setWordWrap(True)
        self.setAlignment(Qt.AlignmentFlag.AlignLeft|Qt.AlignmentFlag.AlignTop)
        self.setSizePolicy(QSizePolicy.Policy.Preferred,QSizePolicy.Policy.Minimum)

    def _fit_height(self):
        margins=self.contentsMargins()
        width=max(1,self.width()-margins.left()-margins.right()-2*self.margin())
        text_height=self.fontMetrics().boundingRect(QRect(0,0,width,1000000),int(Qt.TextFlag.TextWordWrap|Qt.TextFlag.TextExpandTabs),self.text()).height()
        required=max(self.fontMetrics().lineSpacing(),text_height)+margins.top()+margins.bottom()+2*self.margin()+4
        if self.minimumHeight()!=required:self.setMinimumHeight(required)

    def setText(self,text):
        super().setText(text)
        self._fit_height()

    def resizeEvent(self,event):
        super().resizeEvent(event)
        self._fit_height()


class ImageLocationMixin:
    def _install_image_location_tools(self,grid,row):
        self._image_location_searches={};self._image_location_preview=None
        self._image_location_artists=[];self._image_location_source=None;self._image_location_search_key=None;self._image_location_status_pose=None
        self.image_location_container=QWidget();box=QVBoxLayout(self.image_location_container);box.setContentsMargins(0,0,0,0);box.setSpacing(6)
        self.btn_image_location=QToolButton();self.btn_image_location.setAutoRaise(True);self.btn_image_location.setText('图像定位');self.btn_image_location.setCheckable(True)
        self.btn_image_location.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon);self.btn_image_location.setArrowType(Qt.ArrowType.RightArrow)
        self.btn_image_location.setAccessibleName('图像定位：区域识别与双 Mark 定位');header=QHBoxLayout();header.addWidget(self.btn_image_location);header.addStretch(1)
        self.btn_image_preview_clear=QPushButton('清除预览');self.btn_image_preview_clear.setStyleSheet('padding: 3px 8px;');self.btn_image_preview_clear.setToolTip('清除识别预览，保留搜索框与已有 ROI');header.addWidget(self.btn_image_preview_clear);box.addLayout(header)
        self.image_location_tabs=QTabWidget();box.addWidget(self.image_location_tabs);self.image_location_tabs.hide()
        region=QWidget();form=QVBoxLayout(region);form.setContentsMargins(4,6,4,6);form.setSpacing(7)
        self.image_region_bounds=QLabel('先在 XY 图粗框一个区域');self.image_region_bounds.setWordWrap(True);form.addWidget(self.image_region_bounds)
        actions=QHBoxLayout();self.btn_image_region_box=QPushButton('框选搜索范围');self.btn_image_region_detect=QPushButton('识别区域')
        actions.addWidget(self.btn_image_region_box);actions.addWidget(self.btn_image_region_detect);form.addLayout(actions)
        settings=QFormLayout();self.image_region_method=NoWheelComboBox()
        for text,key in [('纹理区域','texture'),('菲索 · 弱纹理','fizeau'),('暗色区域','dark'),('亮色区域','bright')]:self.image_region_method.addItem(text,key)
        settings.addRow('识别方式',self.image_region_method)
        self.image_sensitivity = NoWheelComboBox()
        for label, value in [('标准', 1.), ('宽松', 1.20), ('严格', .88)]:
            self.image_sensitivity.addItem(label, value)
        settings.addRow('灵敏度', self.image_sensitivity)
        self.image_region_method.setToolTip('菲索弱纹理模式抑制定向条纹。请在目标四周留出背景，并核对识别预览。')
        self.image_region_inset=NoWheelDoubleSpinBox();self.image_region_inset.setRange(0,100);self.image_region_inset.setDecimals(4);self.image_region_inset.setSuffix(' mm');self.image_region_inset.setValue(.1);self.image_region_inset.setSingleStep(.01)
        settings.addRow('边缘内缩',self.image_region_inset);form.addLayout(settings)
        self.image_region_holes=QCheckBox('排除可分辨孔洞');form.addWidget(self.image_region_holes)
        self.image_region_status=_ImageResultLabel('粗框只作搜索，预览确认后才写入 ROI。');form.addWidget(self.image_region_status)
        self.btn_image_region_apply=QPushButton('确认写入 ROI');self.btn_image_region_apply.setObjectName('accentBtn');form.addWidget(self.btn_image_region_apply)
        self.image_location_tabs.addTab(region,'区域识别')
        mark=QWidget();m=QVBoxLayout(mark);m.setContentsMargins(4,6,4,6);m.setSpacing(7)
        self.btn_image_mark_n=QPushButton('框选北 Mark');self.btn_image_mark_s=QPushButton('框选南 Mark')
        r=QHBoxLayout();r.addWidget(self.btn_image_mark_n);r.addWidget(self.btn_image_mark_s);m.addLayout(r)
        self.image_mark_bounds=QLabel('分别框选南、北圆孔，避免混入其他孔。');self.image_mark_bounds.setToolTip('南北为物料上的指定身份；同形双孔无法自行判定物料的 180° 反向，请按指定孔位框选。');self.image_mark_bounds.setWordWrap(True);m.addWidget(self.image_mark_bounds)
        self.btn_image_mark_detect=QPushButton('识别双 Mark');m.addWidget(self.btn_image_mark_detect)
        f=QFormLayout();self.image_mark_origin=NoWheelComboBox()
        for text,key in [('双 Mark 中点','mid'),('北 Mark 孔心','north'),('南 Mark 孔心','south')]:self.image_mark_origin.addItem(text,key)
        f.addRow('原点',self.image_mark_origin);m.addLayout(f)
        self.image_mark_zero=QCheckBox('XY 置零');self.image_mark_zero.setChecked(True)
        self.image_mark_rz=QCheckBox('校正 Rz');self.image_mark_rz.setChecked(True)
        self.image_mark_zero.toggled.connect(self.image_mark_origin.setEnabled)
        r=QHBoxLayout();r.addWidget(self.image_mark_zero);r.addWidget(self.image_mark_rz);m.addLayout(r)
        self.image_mark_status=_ImageResultLabel('南 → 北定义 +Y；识别后显示孔心、孔距与拟合残差。');m.addWidget(self.image_mark_status)
        self.btn_image_mark_apply=QPushButton('应用定位');self.btn_image_mark_apply.setObjectName('accentBtn');m.addWidget(self.btn_image_mark_apply)
        self.image_location_tabs.addTab(mark,'双 Mark 定位')
        self.image_location_tabs.currentChanged.connect(lambda *_:self._redraw_image_location())
        self.image_location_hint=QLabel('请先关联光学图；无光学图时图像定位不可用。');self.image_location_hint.setObjectName('mutedNote');self.image_location_hint.setWordWrap(True);box.addWidget(self.image_location_hint)
        grid.addWidget(self.image_location_container,row,0,1,2)
        self.btn_image_location.toggled.connect(self._toggle_image_location)
        self.btn_image_preview_clear.clicked.connect(self._invalidate_image_location_preview)
        self.btn_image_region_box.clicked.connect(lambda:self._start_image_location_box('region'))
        self.btn_image_mark_n.clicked.connect(lambda:self._start_image_location_box('north'))
        self.btn_image_mark_s.clicked.connect(lambda:self._start_image_location_box('south'))
        self.btn_image_region_detect.clicked.connect(self._preview_image_region)
        self.btn_image_mark_detect.clicked.connect(self._preview_image_marks)
        self.btn_image_region_apply.clicked.connect(self._commit_image_region)
        self.btn_image_mark_apply.clicked.connect(self._commit_image_marks)
        for control in (self.image_region_method,self.image_sensitivity,self.image_mark_origin):control.currentIndexChanged.connect(self._invalidate_image_location_preview)
        self.image_region_inset.valueChanged.connect(self._invalidate_image_location_preview)
        for control in (self.image_region_holes,self.image_mark_zero,self.image_mark_rz):control.toggled.connect(self._invalidate_image_location_preview)
        self._sync_image_location()

    def _set_location_expanded(self, expanded):
        changed = self.image_location_tabs.isHidden() == expanded
        self.image_location_hint.setVisible(expanded)
        self.image_location_tabs.setVisible(expanded)
        if not changed:
            return
        # Qt can retain an expanded QWidgetItem heightForWidth after hiding
        # wrapped labels. Renew only the ROI section's layout items, keeping
        # the widgets, focus, values and signals intact.
        child = self.image_location_container.parentWidget()
        while child is not None:
            parent = child.parentWidget()
            layout = parent.layout() if parent else None
            if not isinstance(layout, QVBoxLayout):
                break
            index = layout.indexOf(child)
            if index < 0:
                break
            stretch = layout.stretch(index)
            alignment = layout.itemAt(index).alignment()
            layout.removeWidget(child)
            layout.insertWidget(index, child, stretch, alignment)
            if child.objectName() == 'inspectorSection':
                break
            child = parent

    def _toggle_image_location(self,opened):
        if not opened:self._redraw_image_location()
        self._set_location_expanded(opened and self.optical_overlay is not None)
        self.btn_image_location.setArrowType(Qt.ArrowType.DownArrow if opened else Qt.ArrowType.RightArrow)
        if opened and self.optical_overlay is not None:
            self.canvas.set_focused_view('XY')
            self.optical_mode.setCurrentIndex(self.optical_mode.findData('optical'))
            self._render_optical_overlay(fit=True);self.canvas.ax_xy.figure.canvas.draw_idle()

    def _image_location_key(self):
        image=getattr(self,'optical_overlay',None)
        options=getattr(self,'optical_options',{})
        return (id(image),getattr(self,'_df_version',0),tuple(getattr(self,'transform_pipeline',())),tuple(options.get(k) for k in ALIGN_KEYS))

    def _sync_image_location(self):
        if not hasattr(self,'btn_image_location'):return
        image=getattr(self,'optical_overlay',None)
        source=id(image)
        if source!=self._image_location_source:
            self._image_location_source=source;self._image_location_searches={};self._image_location_preview=None;self._image_location_search_key=None
            self._clear_image_location_artists()
            self.image_region_status.setText('请框选当前图像的搜索范围并识别。')
            self.image_mark_status.setText('请分别框选当前图像的南、北 Mark 并识别。')
            self._image_location_status_pose=None
            self.image_region_bounds.setText('先在 XY 图粗框一个区域');self.image_mark_bounds.setText('分别框选南、北圆孔。')
        if self._image_location_searches and self._image_location_search_key!=self._image_location_key():
            self._image_location_searches={};self._image_location_preview=None
            self._clear_image_location_artists()
            self.image_region_bounds.setText('姿态或标定已变化，请重新框选。');self.image_mark_bounds.setText('姿态或标定已变化，请重新框选。')
        pose=tuple(getattr(self,'transform_pipeline',()))
        if pose!=self._image_location_status_pose:
            self._image_location_status_pose=pose
            if any(a.startswith('MARK2D(') for a in pose):
                self.image_mark_status.setText('当前分析已应用双 Mark 建系；重新识别前请先撤销该次建系。')
            elif self._image_location_preview is None:
                self.image_mark_status.setText('请分别框选当前图像的南、北 Mark 并识别。')
        available=image is not None and self.df_raw is not None and not getattr(self,'_window_destroyed',False)
        self.btn_image_location.setEnabled(available)
        self.btn_image_location.setToolTip('区域识别与双 Mark 定位' if available else '请先关联光学图，图像定位不可用')
        if not available:
            if str(getattr(self,'selection_mode','')).startswith('image_location_'):self.set_delete_selection_mode(show_message=False)
        busy=self._roi_task_busy() if available else False
        self.image_location_tabs.setEnabled(available and not busy)
        self.btn_image_preview_clear.setVisible(bool(self._image_location_preview))
        self.btn_image_preview_clear.setEnabled(available and not busy and bool(self._image_location_preview))
        preview=self._image_location_preview
        valid=bool(preview and preview['key']==self._image_location_key())
        self.btn_image_region_apply.setEnabled(valid and preview['kind']=='region')
        self.btn_image_mark_apply.setEnabled(valid and preview['kind']=='marks' and not any(a.startswith('MARK2D(') for a in self.transform_pipeline))
        self._set_location_expanded(available and self.btn_image_location.isChecked())
        self.image_location_hint.setText('仅定位与创建 ROI；不补高度。参数随现有 Recipe 保存，复用时重新识别。' if available else '请先关联光学图；无光学图时图像定位不可用。')

    def _invalidate_image_location_preview(self,*_):
        old=self._image_location_preview
        if old is not None:
            (self.image_region_status if old['kind']=='region' else self.image_mark_status).setText('预览已清除，请重新识别。')
        self._image_location_preview=None
        self._clear_image_location_artists();self._sync_image_location()
        self.canvas.ax_xy.figure.canvas.draw_idle()

    def _clear_image_location_artists(self):
        for artist in getattr(self,'_image_location_artists',[]):
            try:artist.remove()
            except (ValueError,NotImplementedError):pass
        self._image_location_artists=[]

    def _start_image_location_box(self,role):
        if self.optical_overlay is None or self.df_raw is None or self._roi_task_busy():return
        if role in ('north','south') and any(a.startswith('MARK2D(') for a in self.transform_pipeline):
            self._show_status('双 Mark 已应用；请先撤销该次建系，再重新定位，避免累计变换。',8000);return
        self.btn_image_location.setChecked(True)
        self._invalidate_image_location_preview()
        self.set_delete_selection_mode(show_message=False)
        self.selection_mode='image_location_'+role
        for selector in self.selectors:selector.set_active(True)
        self.canvas.set_focused_view('XY');self.optical_mode.setCurrentIndex(self.optical_mode.findData('optical'))
        self._show_status('请在 XY 光学图粗框'+{'region':'一个待识别区域','north':'北 Mark 圆孔','south':'南 Mark 圆孔'}[role],8000)

    def _capture_image_location_bounds(self,bounds):
        if self.optical_overlay is None or self._roi_task_busy():return
        try:bounds=validate_bounds(bounds)
        except ValueError as exc:self._show_status(str(exc),6000);return
        role=self.selection_mode.removeprefix('image_location_')
        self._image_location_search_key=self._image_location_key()
        self._image_location_searches[role]=bounds
        text=f'X [{bounds[0]:.4f}, {bounds[1]:.4f}]；Y [{bounds[2]:.4f}, {bounds[3]:.4f}] mm'
        if role=='region':self.image_region_bounds.setText(text)
        else:self.image_mark_bounds.setText('北 Mark：'+('已框选' if 'north' in self._image_location_searches else '未框选')+'；南 Mark：'+('已框选' if 'south' in self._image_location_searches else '未框选'))
        self.set_delete_selection_mode(show_message=False)
        self._image_location_preview=None;self._redraw_image_location()

    def _image_location_frame(self):
        image=self.optical_overlay
        correction=alignment_affine(image.base_extent,**{k:self.optical_options[k] for k in ALIGN_KEYS})
        return self._optical_pose()@correction

    def _run_image_location(self,kind,job):
        if self.optical_overlay is None or self.df_raw is None or self._roi_task_busy():return False
        self._invalidate_image_location_preview();key=self._image_location_key()
        status=self.image_region_status if kind=='region' else self.image_mark_status
        status.setText('正在识别，可在下方查看进度或取消。')
        def success(value):
            if self._image_location_key()!=key:return
            self._image_location_preview=dict(key=key,kind=kind,value=value)
            if kind=='region':
                s=value['recognition_summary'];self.image_region_status.setText(f"预览就绪：{s['pixels']:,} 光学像素；孔洞 {s['holes']} 个；工作像素 {min(s['pitch_mm'])*1000:.2f} µm；导入点集内有效高点 {s.get('valid_height_points',0):,}。确认后写入 ROI。")
            else:
                s=value['solution'];n=s['north'];p=s['south']
                self.image_mark_status.setText(f"北孔心 ({n['cx']:.5f}, {n['cy']:.5f}) mm\n南孔心 ({p['cx']:.5f}, {p['cy']:.5f}) mm\n孔距 {s['distance_mm']:.5f} mm\n圆拟合 RMS 北/南：{n['rms_mm']*1000:.3f}/{p['rms_mm']*1000:.3f} µm\n新原点 ({s['cx']:.5f}, {s['cy']:.5f}) mm\nRz 校正 {s['angle']:+.6f}°")
            self._redraw_image_location();self._sync_image_location()
        def failed(message):
            self._invalidate_image_location_preview()
            (self.image_region_status if kind=='region' else self.image_mark_status).setText('识别未完成：'+str(message))
            self._show_status('图像定位失败：'+str(message),15000)
        def cancelled():
            self._invalidate_image_location_preview();status.setText('已取消识别，原数据与已有区域保持不变。')
        return self._run_background_task('区域识别' if kind=='region' else '双 Mark 定位',job,success,failed,timeout_s=75,on_cancel=cancelled)

    def _preview_image_region(self):
        if 'region' not in self._image_location_searches:self._show_status('请先框选区域搜索范围。',6000);return
        image=self.optical_overlay
        if image is None:return
        frame=self._image_location_frame();xyz=tuple(self.df_raw[k].to_numpy(dtype=float) for k in ('X','Y','Z'));pipeline=list(self.transform_pipeline);spec=dict(bounds=self._image_location_searches['region'],method=self.image_region_method.currentData(),inset_mm=self.image_region_inset.value(),exclude_holes=self.image_region_holes.isChecked(),sensitivity=self.image_sensitivity.currentData(),alignment={k:self.optical_options[k] for k in ALIGN_KEYS})
        def task(progress,cancel):
            deadline=time.monotonic()+75;progress(5,'读取当前光学原始像素')
            result=isolated_recognition('regions',image,frame,[spec],cancel=cancel,progress=progress)[0]
            from .pose_operations import evaluate_pose
            progress(98,'统计识别区域内导入点集内有效高点')
            x,y,z=evaluate_pose(*xyz,pipeline)
            result['recognition_summary']['valid_height_points']=int(np.count_nonzero(region_point_mask(x,y,result,cancel,deadline,progress)&np.isfinite(z)))
            return result
        return self._run_image_location('region',task)

    def _preview_image_marks(self):
        if not all(k in self._image_location_searches for k in ('north','south')):self._show_status('请分别框选南、北 Mark。',6000);return
        if self.optical_overlay is None:return
        if any(a.startswith('MARK2D(') for a in self.transform_pipeline):self._show_status('请先撤销已应用的双 Mark 建系，再重新定位。',7000);return
        image=self.optical_overlay;frame=self._image_location_frame()
        definition=dict(searches={k:self._image_location_searches[k] for k in ('north','south')},alignment={k:self.optical_options[k] for k in ALIGN_KEYS},origin=self.image_mark_origin.currentData(),zero=self.image_mark_zero.isChecked(),rotate=self.image_mark_rz.isChecked())
        if not (definition['zero'] or definition['rotate']):self._show_status('请至少选择 XY 置零或 Rz 校正。',6000);return
        def task(progress,cancel):
            deadline=time.monotonic()+75
            return isolated_recognition('marks',image,frame,definition,cancel=cancel,progress=progress)
        return self._run_image_location('marks',task)

    def _checked_image_preview(self,kind):
        p=self._image_location_preview
        if self.optical_overlay is None or self._roi_task_busy() or not p or p['kind']!=kind or p['key']!=self._image_location_key():
            self._show_status('预览已失效或任务未结束，请重新识别后确认。',7000);return None
        return deepcopy(p['value'])

    def _commit_image_region(self):
        roi=self._checked_image_preview('region')
        if roi is None:return
        self._image_location_preview=None;self._clear_image_location_artists()
        self._add_roi_shape(roi)
        self.image_region_status.setText('已写入 ROI；可继续框选其他区域，或在原有区域列表中管理。')
        self._sync_image_location()

    def _commit_image_marks(self):
        value=self._checked_image_preview('marks')
        if value is None:return
        if any(a.startswith('MARK2D(') for a in self.transform_pipeline):return
        self._image_location_preview=None;self._clear_image_location_artists()
        from .roi_tools import transform_xy_rois
        from .image_recognition import mark_matrix
        try:
            moved=transform_xy_rois(self.roi_shapes,mark_matrix(value['solution']))
            self.roi_shapes=moved;value['follow_rois']=True
        except ValueError as exc:
            value['follow_rois']=False;self._show_status(str(exc),12000)
        self._append_transform(encode_mark(value))
        roi_note='已有 XY 几何区域同步随动。' if value.get('follow_rois') else '已有区域坐标保持，请在建系后核对。'
        origin_note='已按所选参考置零。' if value['zero'] else '仅校正 Rz，保留当前坐标原点。'
        self.image_mark_status.setText('已应用定位：点云与底图同步，Z 高度不变。'+origin_note+roi_note+'可用 Ctrl+Z 撤销。')
        self._sync_image_location()

    def _redraw_image_location(self):
        self._clear_image_location_artists();self._draw_image_location_preview(self.canvas.ax_xy);self.canvas.ax_xy.figure.canvas.draw_idle()

    def _draw_image_location_preview(self,ax):
        if self.optical_overlay is None or not self.btn_image_location.isChecked():return
        self._clear_image_location_artists()
        p=self._image_location_preview
        active_kind='region' if self.image_location_tabs.currentIndex()==0 else 'marks'
        for role,b in self._image_location_searches.items():
            if (role=='region') != (active_kind=='region'):continue
            patch=Rectangle((b[0],b[2]),b[1]-b[0],b[3]-b[2],fill=False,edgecolor='#3783bd',linestyle='--',linewidth=1.1,zorder=7)
            ax.add_patch(patch);self._image_location_artists.append(patch)
        if not p or p['key']!=self._image_location_key() or p['kind']!=active_kind:return
        if p['kind']=='region':
            artist=LineCollection(p['value']['contours'],colors='#238b45',linewidths=1.5,zorder=8);ax.add_collection(artist);self._image_location_artists.append(artist)
        else:
            s=p['value']['solution'];n=s['north'];south=s['south']
            line,=ax.plot([south['cx'],n['cx']],[south['cy'],n['cy']],color='#17a2b8',linewidth=1.3,zorder=8);self._image_location_artists.append(line)
            for text,c in [('北 Mark',n),('南 Mark',south)]:
                circle=Circle((c['cx'],c['cy']),c['radius'],fill=False,edgecolor='#17a2b8',linewidth=1.8,zorder=8);ax.add_patch(circle);self._image_location_artists.append(circle)
                cross,=ax.plot(c['cx'],c['cy'],marker='+',color='#17a2b8',zorder=9);self._image_location_artists.append(cross)
                self._image_location_artists.append(ax.annotate(text,(c['cx'],c['cy']),xytext=(8,8),textcoords='offset points',color='#12768a',zorder=9))
            cross,=ax.plot(s['cx'],s['cy'],marker='+',markersize=12,color='#337fb8',zorder=9);self._image_location_artists.append(cross)
            self._image_location_artists.append(ax.annotate('新原点' if s['zero'] else '原点保留',(s['cx'],s['cy']),xytext=(8,8),textcoords='offset points',color='#337fb8',zorder=9))

    def _has_image_location_recipe(self):
        return any(a.startswith('MARK2D(') for a in self.transform_pipeline) or any(r.get('type')=='optical_region' for r in self.roi_shapes)

    def _image_location_recipe_config(self):
        if not self._has_image_location_recipe():return None
        alignment={k:self.optical_options[k] for k in ALIGN_KEYS}
        if self.optical_overlay is None:
            definitions=[decode_mark(a) for a in self.transform_pipeline if a.startswith('MARK2D(')]
            definitions += [r['recognition'] for r in self.roi_shapes if r.get('type')=='optical_region']
            alignment=next((d['alignment'] for d in definitions if 'alignment' in d),alignment)
        return dict(version=1,alignment=deepcopy(alignment))

    def _prepare_image_location_recipe(self,recipe):
        if not has_operations(recipe):return recipe
        if self.optical_overlay is None or self.df_raw is None:raise ValueError('图像定位 Recipe 需要先导入并关联光学图；未使用旧识别结果')
        from .image_location_recipe import replay
        image=self.optical_overlay;xyz=tuple(self.df_raw[k].to_numpy(dtype=float) for k in ('X','Y','Z'))
        key=self._image_location_key()
        def run(progress,cancel):return replay(recipe,image,xyz,cancel=cancel,progress=progress)
        if self.isVisible():
            from .workers import run_cancelable_dialog
            result=run_cancelable_dialog(self,'重新执行图像定位 Recipe',run,modal=True,timeout_s=75)
        else:result=run(None,None)
        if key!=self._image_location_key():raise ValueError('识别期间数据或姿态已变化，停止应用 Recipe')
        return result
