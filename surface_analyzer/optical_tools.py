"""GUI adapter for display-only image association; analysis never reads this state."""
from dataclasses import replace
from pathlib import Path
import numpy as np
from PyQt6.QtCore import Qt, QSignalBlocker
from PyQt6.QtWidgets import (QWidget, QHBoxLayout, QVBoxLayout, QPushButton,
    QLabel, QSlider, QFileDialog, QDialog, QFormLayout, QDialogButtonBox, QCheckBox)
from matplotlib.transforms import Affine2D
from .widgets import NoWheelComboBox, NoWheelDoubleSpinBox
from .optical_overlay import OpticalOverlay, load_external_image, grid_extent, alignment_affine
from .pose_operations import evaluate_pose


class OpticalToolsMixin:
    @staticmethod
    def _default_optical_options():
        return dict(mode='overlay', alpha=0.45, dx=0., dy=0., angle=0., sx=1., sy=1., flip_x=False, flip_y=False)

    def _install_optical_tools(self):
        self.optical_overlay = None
        self.optical_options = self._default_optical_options()
        card = self.canvas._cards[1]
        header = card.header_layout
        self.btn_optical = QPushButton('显示 ▾')
        self.btn_optical.setFixedHeight(24)
        self.btn_optical.setStyleSheet('padding: 1px 8px;')
        self.btn_optical.setMinimumWidth(self.btn_optical.fontMetrics().horizontalAdvance('显示 ▾') + 20)
        self.btn_optical.setToolTip('显示内容、网格/点图和光学底图；仅影响显示，不改变计算。')
        header.insertWidget(header.count()-2, self.btn_optical)
        self.btn_optical.clicked.connect(self._show_optical_panel)
        self.optical_bar = QWidget(self, Qt.WindowType.Popup)
        self.optical_bar.setObjectName('opticalSettingsPanel')
        self.optical_bar.setMinimumWidth(360)
        self.optical_bar.setMaximumWidth(480)
        box = QVBoxLayout(self.optical_bar)
        box.setContentsMargins(16,14,16,14); box.setSpacing(12)
        title=QLabel('XY 显示'); title.setObjectName('stepTitle'); box.addWidget(title)
        self.btn_optical_load=QPushButton('关联同源图片…')
        box.addWidget(self.btn_optical_load)
        self.btn_optical_load.clicked.connect(self._load_optical_from_panel)
        form=QFormLayout(); form.setSpacing(10); box.addLayout(form)
        self.optical_mode = NoWheelComboBox()
        for label,key in [('高度图','height'),('光学图','optical'),('叠加对比','overlay')]:
            self.optical_mode.addItem(label,key)
        self.optical_mode.setAccessibleName('光学底图视图')
        form.addRow('显示内容',self.optical_mode)
        # Reuse the existing selector and its rendering signal; it now lives in
        # the popup instead of occupying a second permanent header button.
        self.canvas.xy_mode.show()
        form.addRow('高度显示',self.canvas.xy_mode)
        form.addRow('',self.canvas.btn_xy_filtered_toggle)
        self.optical_alpha = QSlider(Qt.Orientation.Horizontal)
        self.optical_alpha.setRange(0,100)
        self.optical_alpha.setToolTip('高度图不透明度；不改变分析点和结果')
        self.optical_alpha_label=QLabel('高度图不透明度')
        form.addRow(self.optical_alpha_label,self.optical_alpha)
        row=QHBoxLayout(); row.setSpacing(10)
        self.btn_optical_align=QPushButton('方向与对齐…')
        self.btn_optical_clear=QPushButton('移除底图')
        row.addWidget(self.btn_optical_align); row.addWidget(self.btn_optical_clear)
        box.addLayout(row)
        self.optical_hint=QLabel('先关联同源图片，或导入包含光学层的 PLUX / ASC / DATX。')
        self.optical_hint.setWordWrap(True); self.optical_hint.setObjectName('mutedNote')
        box.addWidget(self.optical_hint)
        self.optical_mode.currentIndexChanged.connect(self._optical_display_changed)
        self.optical_alpha.valueChanged.connect(self._optical_display_changed)
        self.btn_optical_align.clicked.connect(self._edit_optical_alignment)
        self.btn_optical_clear.clicked.connect(self._clear_optical_image)
        self._sync_optical_controls()

    def _show_optical_panel(self):
        self._sync_optical_controls()
        self.optical_bar.adjustSize()
        point=self.btn_optical.mapToGlobal(self.btn_optical.rect().bottomLeft())
        screen=self.btn_optical.screen().availableGeometry()
        point.setX(max(screen.left(),min(point.x(),screen.right()-self.optical_bar.width())))
        point.setY(max(screen.top(),min(point.y(),screen.bottom()-self.optical_bar.height())))
        self.optical_bar.move(point)
        self.optical_bar.show()

    def _load_optical_from_panel(self):
        self.optical_bar.hide()
        self._choose_optical_image()

    def _sync_optical_controls(self):
        if not hasattr(self,'optical_bar'):return
        image=getattr(self,'optical_overlay',None)
        options=getattr(self,'optical_options',None) or self._default_optical_options()
        for control in (self.btn_optical_align, self.btn_optical_clear):
            control.setEnabled(image is not None)
        self.btn_optical_load.setText('更换同源图片…' if image is not None else '关联同源图片…')
        self.optical_alpha.setVisible(image is not None and options['mode']=='overlay')
        self.optical_alpha_label.setVisible(image is not None and options['mode']=='overlay')
        with QSignalBlocker(self.optical_mode), QSignalBlocker(self.optical_alpha):
            self.optical_mode.setCurrentIndex(max(0,self.optical_mode.findData(options['mode'] if image is not None else 'height')))
            self.optical_alpha.setValue(round(options['alpha']*100))
        if image is not None:
            self.optical_hint.setText(image.mapping_status+' · 仅定位；无高度处不参与计算')
            self.optical_hint.setToolTip(image.notes+'\n关联仅保留在当前会话，Recipe 和工作组导出暂不包含底图。')
        else:
            self.optical_hint.setText('尚未关联底图；计算仍使用当前有效高度点。')
            self.optical_hint.setToolTip('关联同源图片后，请确认物理范围与方向。')
        self.optical_alpha.setEnabled(options['mode']=='overlay')
        if hasattr(self,'_sync_image_location'):self._sync_image_location()

    def _optical_display_changed(self,*_):
        if self.optical_overlay is None and self.optical_mode.currentData() != 'height':
            self._sync_optical_controls()
            self._load_optical_from_panel()
            return
        self.optical_options['mode']=self.optical_mode.currentData()
        self.optical_options['alpha']=self.optical_alpha.value()/100
        self.optical_alpha.setVisible(self.optical_overlay is not None and self.optical_options['mode']=='overlay')
        self.optical_alpha_label.setVisible(self.optical_overlay is not None and self.optical_options['mode']=='overlay')
        self._render_optical_overlay()
        self.canvas.ax_xy.figure.canvas.draw_idle()

    def _clear_optical_image(self):
        self.optical_overlay=None
        self.optical_hint.setText('底图已移除；高度数据和分析结果保持不变。')
        self._sync_optical_controls()
        self._render_optical_overlay()
        self.canvas.ax_xy.figure.canvas.draw_idle()

    def _choose_optical_image(self):
        if self.df_raw is None or self._roi_task_busy():
            self._show_status('请先载入高度数据并等待当前任务完成。',5000);return
        path,_=QFileDialog.getOpenFileName(self,'关联当前高度文件的同源图片','','光学图片 (*.bmp *.png *.tif *.tiff *.jpg *.jpeg *.csv)')
        if not path:return
        revision=self._df_version
        source=str(self.import_info.get('source_path',''))
        grid=self.import_info.get('source_grid')
        if grid:
            extent=grid_extent(grid['shape'],grid['pitch'],grid['origin'])
        else:
            x=self.df_raw['X'].to_numpy();y=self.df_raw['Y'].to_numpy()
            extent=(float(x.min()),float(x.max()),float(y.min()),float(y.max()))
        def task(progress,cancel_event):
            return load_external_image(path,cancel_event=cancel_event,progress=progress)
        def success(result):
            if self._df_version!=revision or str(self.import_info.get('source_path',''))!=source:return
            image,size=result
            matched_grid = None
            # Pixel dimensions identify either a phase crop or a full-camera
            # image. Do not stretch a camera photo onto a smaller height crop.
            for candidate in (grid, self.import_info.get('camera_grid')):
                if candidate and tuple(reversed(candidate['shape'])) == tuple(size):
                    matched_grid = candidate
                    break
            linked_extent = (grid_extent(matched_grid['shape'],matched_grid['pitch'],matched_grid['origin'])
                             if matched_grid else extent)
            status = ('网格尺寸匹配（请核对同源与方向）' if matched_grid
                      else '待确认：请核对全视野范围与方向')
            try:
                self.optical_overlay=OpticalOverlay(image,linked_extent,(str(path),),'external_single',status,
                    f'原图 {size[0]}×{size[1]}；仅当完整视野和坐标范围一致时可直接使用。散点包围框只作初始猜测。')
            except ValueError as exc:
                self._show_status(str(exc),10000);return
            self.optical_options=self._default_optical_options()
            # imshow uses origin=lower. Mirror indices decreasing in physical space.
            if matched_grid or grid:
                dx,dy = (matched_grid or grid)['pitch']
                self.optical_options.update(flip_x=bool(dx<0), flip_y=bool(dy<0))
            self._sync_optical_controls();self._render_optical_overlay(fit=True)
            self.canvas.ax_xy.figure.canvas.draw_idle()
            self._show_status('光学图已关联；请用“方向/对齐”确认原始物理范围和孔位对应关系。',15000)
        self._run_background_task('关联光学图片',task,success,
            lambda message:self._show_status('光学图读取失败：'+str(message),15000))

    def _optical_pose(self):
        key=(id(self.df_raw),self._df_version,tuple(self.transform_pipeline))
        if getattr(self,'_optical_pose_key',None)!=key:
            if not self.transform_pipeline:matrix=np.eye(3)
            else:
                _,_,_,matrix=evaluate_pose(self.df_raw['X'].to_numpy(),self.df_raw['Y'].to_numpy(),self.df_raw['Z'].to_numpy(),self.transform_pipeline,return_affine=True)
            self._optical_pose_key=key;self._optical_pose_matrix=matrix
        return self._optical_pose_matrix

    def _render_optical_overlay(self, *, fit=False):
        if not hasattr(self,'xy_raster'):return
        controller=self.xy_raster;ax=self.canvas.ax_xy
        image=getattr(self,'optical_overlay',None)
        artist=getattr(controller,'optical_artist',None)
        options=getattr(self,'optical_options',None) or self._default_optical_options()
        mode=options['mode'] if image is not None else 'height'
        if image is not None and self.df_raw is not None:
            if artist is None or artist.axes is None:
                limits=ax.get_xlim(),ax.get_ylim()
                artist=ax.imshow(image.image,extent=image.base_extent,origin='lower',interpolation='nearest',cmap='gray',vmin=0,vmax=255,zorder=1)
                controller.optical_artist=artist
                ax.set_xlim(limits[0],emit=False);ax.set_ylim(limits[1],emit=False)
            else:artist.set_data(image.image);artist.set_extent(image.base_extent)
            correction=alignment_affine(image.base_extent,**{k:options[k] for k in ('dx','dy','angle','sx','sy','flip_x','flip_y')})
            matrix=self._optical_pose() @ correction
            artist.set_transform(Affine2D(matrix)+ax.transData)
            artist.set_visible(mode!='height')
            if fit and mode!='height':
                xmin,xmax,ymin,ymax=image.base_extent
                corners=matrix @ np.array([[xmin,xmax,xmax,xmin],[ymin,ymin,ymax,ymax],[1,1,1,1]])
                lo=corners[:2].min(axis=1);hi=corners[:2].max(axis=1);pad=(hi-lo)*.03
                ax.set_xlim(lo[0]-pad[0],hi[0]+pad[0]);ax.set_ylim(lo[1]-pad[1],hi[1]+pad[1])
        elif artist is not None:
            if artist.axes is not None:
                try:artist.remove()
                except (ValueError, NotImplementedError):pass
            controller.optical_artist=None
        self.canvas.colorbar_canvas.setVisible(mode!='optical')
        self.canvas.xy_mode.setEnabled(mode!='optical')
        if mode=='height':ax.grid(True, linestyle='-', linewidth=.7, color='#edf0f3')
        else:ax.grid(False)
        # Do not touch region outlines, temporary selection, or measurement data.
        heights=[controller.image,controller.scatter,controller.scatter_filtered]
        heights+=getattr(self,'_optical_height_artists',[])
        for item in heights:
            if item is not None and item.axes is ax:
                item.set_visible(mode!='optical' and (item is not controller.image or not controller.detail_mode) and
                    (item not in (controller.scatter,controller.scatter_filtered) or controller.detail_mode))
                item.set_alpha(options['alpha'] if mode=='overlay' else 1.)
        if hasattr(self,'_sync_image_location'):self._sync_image_location()
        for item in (controller.overlay,controller.scatter_roi):
            if item is not None:item.set_visible(mode!='optical' and (controller.detail_mode if item is controller.scatter_roi else not controller.detail_mode))

    def _edit_optical_alignment(self):
        image=getattr(self,'optical_overlay',None)
        if image is None or self._roi_task_busy():return
        revision=self._df_version
        dialog=QDialog(self);dialog.setWindowTitle('光学底图方向与坐标范围')
        layout=QVBoxLayout(dialog);note=QLabel('以下均为姿态变换前的原始物理坐标。\n全视野图像不能缩放到有效高度区域；请按仪器视野或已知标记设置。\n确认后沿用主控姿态变换；不会修改测点或当前 ROI。');note.setWordWrap(True);layout.addWidget(note)
        form=QFormLayout();layout.addLayout(form);fields={}
        options=dict(self.optical_options)
        for key,label,value in list(zip(('xmin','xmax','ymin','ymax'),('图像左边界 X (mm)','图像右边界 X (mm)','图像首行 Y 边界 (mm)','图像末行 Y 边界 (mm)'),image.base_extent))+[(k,label,options[k]) for k,label in [('dx','偏移 X (mm)'),('dy','偏移 Y (mm)'),('angle','图像旋转 (°)'),('sx','X 缩放'),('sy','Y 缩放')]]:
            spin=NoWheelDoubleSpinBox();spin.setDecimals(6);spin.setRange(.000001 if key in ('sx','sy') else -1e9,1e9);spin.setValue(value);fields[key]=spin;form.addRow(label,spin)
        flips={}
        for key,label in [('flip_x','左右翻转'),('flip_y','上下翻转')]:
            widget=QCheckBox(label);widget.setChecked(options[key]);flips[key]=widget;form.addRow(widget)
        error=QLabel();error.setWordWrap(True);layout.addWidget(error)
        buttons=QDialogButtonBox(QDialogButtonBox.StandardButton.Ok|QDialogButtonBox.StandardButton.Cancel);layout.addWidget(buttons)
        def accept():
            if revision!=self._df_version or self._roi_task_busy():error.setText('当前数据已变化或任务正在运行，请关闭后重试。');return
            try:
                extent=tuple(fields[k].value() for k in ('xmin','xmax','ymin','ymax'))
                result=replace(image,base_extent=extent,mapping_status='用户已确认映射')
                updated=dict(options);updated.update({k:fields[k].value() for k in ('dx','dy','angle','sx','sy')});updated.update({k:w.isChecked() for k,w in flips.items()})
                alignment_affine(extent,**{k:updated[k] for k in ('dx','dy','angle','sx','sy','flip_x','flip_y')})
            except ValueError as exc:error.setText(str(exc));return
            self.optical_overlay=result;self.optical_options=updated
            self._sync_optical_controls();self._render_optical_overlay(fit=True);self.canvas.ax_xy.figure.canvas.draw_idle();dialog.accept()
        buttons.accepted.connect(accept);buttons.rejected.connect(dialog.reject);dialog.exec()
