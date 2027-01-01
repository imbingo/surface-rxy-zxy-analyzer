"""Compact ROI inspector/editor and explicit in-plane pose correction."""
from copy import deepcopy
import math
import numpy as np
from PyQt6.QtCore import Qt,QSignalBlocker
from PyQt6.QtWidgets import (QWidget,QLabel,QPushButton,QVBoxLayout,QHBoxLayout,QFormLayout,
 QDialog,QDialogButtonBox,QDoubleSpinBox,QComboBox,QMessageBox,QMenu)
from .widgets import NoWheelComboBox, NoWheelDoubleSpinBox
from .pose_operations import rz_action,parse_rz,rotate_xy

TYPES=('rect','smart_face','circle','point','line')
NAMES={'rect':'矩形','circle':'圆形','point':'点','line':'线','smart_face':'智能抓面','optical_region':'区域识别'}

def follow_rois(shapes,degrees,cx,cy):
    result=deepcopy(shapes)
    for roi in result:
        if roi.get('type')=='smart_face' or roi.get('view','XY')!='XY':
            raise ValueError('随物料旋转目前支持 XY 几何区域；存在智能抓面或 XZ/YZ 区域，请选择保留区域坐标。')
        roi['cx'],roi['cy']=map(float,rotate_xy(roi['cx'],roi['cy'],degrees,cx,cy))
        if roi.get('type')=='optical_region':
            from .image_recognition import pixel_affine
            from .pose_operations import evaluate_pose
            _,_,_,matrix=evaluate_pose(np.array([0.]),np.array([0.]),np.array([0.]),[rz_action(degrees,cx,cy)],return_affine=True)
            roi['pixel_to_xy']=(matrix@np.asarray(roi['pixel_to_xy'])).tolist()
            roi['contours']=[(np.asarray(line)@matrix[:2,:2].T+matrix[:2,2]).tolist() for line in roi['contours']]
            x0,x1,y0,y1=roi['recognition']['bounds'];corners=np.array([[x0,y0],[x0,y1],[x1,y0],[x1,y1]])@matrix[:2,:2].T+matrix[:2,2]
            roi['recognition']['bounds']=[float(corners[:,0].min()),float(corners[:,0].max()),float(corners[:,1].min()),float(corners[:,1].max())]
        if roi.get('type')=='line':roi['x2'],roi['y2']=map(float,rotate_xy(roi['x2'],roi['y2'],degrees,cx,cy))
        if roi.get('type')=='rect':roi['angle_deg']=float(roi.get('angle_deg',0))+degrees
    return result


def transform_xy_rois(shapes,matrix):
    """Rigid XY frame change, preserving selected physical material."""
    matrix=np.asarray(matrix,float);result=deepcopy(shapes)
    if any(r.get('type')=='smart_face' or r.get('view','XY')!='XY' for r in result):
        raise ValueError('含 XZ/YZ 或智能抓面区域，保留原 ROI 坐标；请建系后核对区域。')
    angle=float(np.degrees(np.arctan2(matrix[1,0],matrix[0,0])))
    def move(x,y):return matrix[:2,:2]@np.array([x,y])+matrix[:2,2]
    for r in result:
        r['cx'],r['cy']=map(float,move(r['cx'],r['cy']))
        if r['type']=='rect':r['angle_deg']=float(r.get('angle_deg',0))+angle
        elif r['type']=='line':r['x2'],r['y2']=map(float,move(r['x2'],r['y2']))
        elif r['type']=='optical_region':
            r['pixel_to_xy']=(matrix@np.asarray(r['pixel_to_xy'])).tolist()
            r['contours']=[(np.asarray(p)@matrix[:2,:2].T+matrix[:2,2]).tolist() for p in r['contours']]
            x0,x1,y0,y1=r['recognition']['bounds'];points=np.array([[x0,y0],[x0,y1],[x1,y0],[x1,y1]])@matrix[:2,:2].T+matrix[:2,2]
            r['recognition']['bounds']=[float(points[:,0].min()),float(points[:,0].max()),float(points[:,1].min()),float(points[:,1].max())]
    return result

class ROIToolsMixin:
    def _roi_task_busy(self):
        return self._workspace_busy() or bool(getattr(self,'_closing_after_task',False) or getattr(self,'_window_destroyed',False))

    def _install_roi_inspector(self, layout):
        panel=QWidget();box=QVBoxLayout(panel);box.setContentsMargins(0,0,0,0);box.setSpacing(5)
        self.roi_details=QLabel('选择一个区域，查看坐标与尺寸。');self.roi_details.setWordWrap(True)
        self.roi_details.setObjectName('roiCoordinateDetails')
        self.roi_details.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        box.addWidget(self.roi_details)
        self.btn_roi_edit=QPushButton('编辑当前');self.btn_roi_precise=QPushButton('精确创建…')
        self.btn_roi_edit.clicked.connect(lambda:self._edit_roi_dialog(False))
        self.btn_roi_precise.clicked.connect(lambda:self._edit_roi_dialog(True))
        self.roi_region_list.currentRowChanged.connect(self._update_roi_details)
        self.roi_region_list.itemDoubleClicked.connect(lambda *_:self._edit_roi_dialog(False))
        self.roi_details_panel = panel
        layout.addWidget(panel,8,0,1,2)
        self._update_roi_details()

    def _selected_roi_record(self):
        index=self.cb_roi_select.currentIndex()
        return self.roi_shapes[index] if 0<=index<len(self.roi_shapes) else None

    def _update_roi_details(self,*_):
        if not hasattr(self,'roi_details'):return
        roi=self._selected_roi_record();self.btn_roi_edit.setEnabled(roi is not None and roi.get('type')!='optical_region')
        self.roi_details_panel.setVisible(roi is not None)
        if roi is None:self.roi_details.setText('选择一个区域，查看坐标与尺寸。');return
        typ=roi.get('type');typ='rect' if typ=='rectangle' else typ;view=roi.get('view','XY')
        name=roi.get('name',f"ROI {roi.get('id','')}")
        if typ=='optical_region':
            b=roi['recognition']['bounds'];summary=roi['recognition_summary']
            text=f"{name} · 区域识别 · XY\n搜索 X=[{b[0]:.4f}, {b[1]:.4f}] mm\n搜索 Y=[{b[2]:.4f}, {b[3]:.4f}] mm\n工作像素 {min(summary['pitch_mm'])*1000:.2f} µm；识别孔洞 {summary['holes']} 个\n修改边界请重新识别；原有高度无补点。"
        elif typ=='smart_face':
            text=f"{name} · 智能抓面\n种子 XYZ = ({roi.get('seed_x',0):.4f}, {roi.get('seed_y',0):.4f}, {roi.get('seed_z',0):.5f}) mm\n容差 {roi.get('z_tolerance_mm',0):.4f} mm"
        else:
            first,second=('X','Y') if view=='XY' else (('X','Z') if view=='XZ' else ('Y','Z'))
            unit='µm（创建时残差坐标）' if view!='XY' and roi.get('display_mode','raw_z_mm')!='raw_z_mm' else 'mm'
            text=f"{name} · {view} {NAMES.get(typ,typ)} · 当前分析坐标\n{first}={roi['cx']:.4f} mm；{second}={roi['cy']:.4f} {unit}"
            if typ=='rect':
                text+=f"\n宽={roi['width']:.4f} mm；高={roi['height']:.4f} {unit}"
                angle=float(roi.get('angle_deg',0))
                if angle:text+=f"；方向={angle:.4f}°"
                else:text+=f"\n{first}范围 [{roi['cx']-roi['width']/2:.4f}, {roi['cx']+roi['width']/2:.4f}]；{second}范围 [{roi['cy']-roi['height']/2:.4f}, {roi['cy']+roi['height']/2:.4f}]"
            elif typ in ('circle','point'):text+=f"\n{'捕获半径' if typ=='point' else '半径'}={roi['radius']:.4f} mm"
            elif typ=='line':text+=f"\n终点=({roi['x2']:.4f}, {roi['y2']:.4f}) mm；带宽={roi['band_width']:.4f} mm"
        if typ=='point' and self.df_raw is not None:
            x,y,z=self.get_final_transformed_data(self.df_raw)
            mask=self._manual_roi_mask_for_arrays(x,y,z,roi,eligible=self.manual_mask)
            indices=np.flatnonzero(mask)
            if indices.size:
                i=int(indices[0]);distance=float(np.hypot(x[i]-roi['cx'],y[i]-roi['cy']))
                text+=f"\n捕获 XYZ=({x[i]:.4f}, {y[i]:.4f}, {z[i]:.5f}) mm；偏差={distance:.5f} mm"
            else:text+='\n捕获范围内无有效测点'
        self.roi_details.setText(text)

    def _sync_roi_input_state(self):
        if not hasattr(self,'cb_roi_shape'):return
        smart=self.cb_roi_shape.currentIndex()==1
        if hasattr(self,'chk_roi_advanced'):
            self.chk_roi_advanced.setVisible(smart)
            self.roi_advanced_widget.setVisible(smart and self.chk_roi_advanced.isChecked())
            for widget in (self.lbl_roi_w,self.spin_roi_w,self.lbl_roi_h,self.spin_roi_h):widget.setEnabled(not smart)
            for widget in (self.lbl_smart_mode,self.cb_smart_mode,self.lbl_smart_sensitivity,self.cb_smart_sensitivity,self.lbl_smart_tol,self.spin_smart_tol,self.lbl_smart_tol_hint):widget.setEnabled(smart)
            for widget in (self.lbl_smart_dilate,self.spin_smart_dilate,self.lbl_smart_erode,self.spin_smart_erode):widget.setEnabled(False)
            self.btn_roi_add_input.setEnabled(not smart)
        if hasattr(self,'btn_roi_precise'):self.btn_roi_precise.setVisible(not smart)
        if not hasattr(self,'btn_roi_mouse'):return
        typ=TYPES[self.cb_roi_shape.currentIndex()]
        self.btn_roi_mouse.setText(('退出' if self.btn_roi_mouse.isChecked() else '开始')+NAMES[typ]+('抓取' if smart else '选择'))
        if self.selection_mode.startswith('roi_') and self.btn_roi_mouse.isChecked():self.selection_mode='roi_'+('smart' if typ=='smart_face' else typ)

    def start_mouse_roi(self,checked=None):
        if self._roi_task_busy():return
        checked=self.btn_roi_mouse.isChecked() if checked is None else checked
        if not checked:self.set_delete_selection_mode(show_message=True);return
        typ=TYPES[self.cb_roi_shape.currentIndex()];self.selection_mode='roi_'+('smart' if typ=='smart_face' else typ)
        self._sync_roi_input_state()
        self._show_status({'point':'在 XY 点击位置，捕获半径内最近的有效测点；可用精确创建调整半径。','line':'在 XY 拖动指定起终点，按带宽选择线段周围测点。','circle':'在 XY 按下确定圆心，拖动到圆周。','rect':'在 XY/XZ/YZ 拖动创建矩形区域。','smart_face':'在 XY 点击种子点，智能抓取连续面。'}[typ],10000)

    def _create_drag_roi(self,x1,y1,x2,y2):
        if self._roi_task_busy():return
        typ='circle' if self.selection_mode=='roi_circle' else 'line'
        if np.hypot(x2-x1,y2-y1)<=1e-12:return
        roi={'type':typ,'view':'XY','cx':x1,'cy':y1}
        if typ=='circle':roi['radius']=float(np.hypot(x2-x1,y2-y1))
        else:roi.update(x2=x2,y2=y2,band_width=float(getattr(self,'_roi_line_width',.1)))
        self._add_roi_shape(roi,keep_roi_mode=True)

    def _handle_roi_rz_click(self,event):
        mode=getattr(self,'selection_mode','delete')
        if mode not in ('roi_point','rz_axis'):return False
        if self._roi_task_busy():return True
        button=getattr(getattr(event,'button',None),'value',getattr(event,'button',None))
        if button!=1 or getattr(event,'dblclick',False):return True
        if event.inaxes is not self.canvas.ax_xy or event.xdata is None or event.ydata is None:return True
        if mode=='rz_axis':
            callback=getattr(self,'_rz_point_receiver',None)
            if callback:callback(float(event.xdata),float(event.ydata))
        elif self.df_raw is not None:
            self._add_roi_shape({'type':'point','view':'XY','cx':float(event.xdata),'cy':float(event.ydata),'radius':float(getattr(self,'_roi_point_radius',.1))},keep_roi_mode=True)
            if not len(self.active_idx):self._show_status('捕获半径内没有有效测点；请调整坐标或半径，不会选取远处的点。',10000)
        return True

    def _edit_roi_dialog(self,create=False):
        if self._roi_task_busy():self._show_status('请等待当前任务结束后编辑区域。',5000);return
        current=self._selected_roi_record()
        if not create and current is None:return
        if not create and current.get('type')=='optical_region':
            self._show_status('识别区域请在图像定位中重新框选和识别。',7000);return
        typ=TYPES[self.cb_roi_shape.currentIndex()] if create else current['type']
        if typ=='smart_face' and create:return
        roi=({'type':typ,'view':'XY','cx':0.,'cy':0.,'width':1.,'height':1.,'radius':getattr(self,'_roi_point_radius',.1),'x2':1.,'y2':0.,'band_width':getattr(self,'_roi_line_width',.1)} if create else deepcopy(current))
        dialog=QDialog(self);dialog.setWindowTitle(('创建' if create else '编辑')+NAMES[typ]+' ROI');dialog.setMinimumWidth(420)
        layout=QVBoxLayout(dialog);form=QFormLayout();layout.addLayout(form);fields={}
        def field(key,label,value,positive=False):
            spin=NoWheelDoubleSpinBox();spin.setObjectName('roiEdit_'+key);spin.setDecimals(6);spin.setRange(.000001 if positive else -1e9,1e9);spin.setValue(value);fields[key]=spin;form.addRow(label,spin)
        if typ=='smart_face':
            for key,label in [('seed_x','种子 X (mm)'),('seed_y','种子 Y (mm)'),('seed_z','种子 Z (mm)'),('z_tolerance_mm','抓面容差 (mm)')]:field(key,label,roi.get(key,0),key=='z_tolerance_mm')
        else:
            view=roi.get('view','XY');axes=('X','Y') if view=='XY' else (('X','Z') if view=='XZ' else ('Y','Z'))
            unit='µm' if view!='XY' and roi.get('display_mode','raw_z_mm')!='raw_z_mm' else 'mm'
            form.addRow(QLabel(f'{view} · 当前分析坐标；不改变原始数据'))
            field('cx',axes[0]+' / 起点 ('+'mm)',roi['cx']);field('cy',axes[1]+' / 起点 ('+unit+')',roi['cy'])
            if typ=='rect':
                field('width','宽度 (mm)',roi.get('width',1),True);field('height','高度 ('+unit+')',roi.get('height',1),True);field('angle_deg','矩形方向 (°)',roi.get('angle_deg',0))
            elif typ in ('circle','point'):field('radius','捕获半径 (mm)' if typ=='point' else '半径 (mm)',roi.get('radius',.1),True)
            elif typ=='line':
                field('x2','终点 X (mm)',roi['x2']);field('y2','终点 Y (mm)',roi['y2']);field('band_width','选取带宽 (mm)',roi['band_width'],True)
        note=QLabel('点：只选半径内最近有效点。线：选取有限线段及圆形端帽带内的实际测点。' if typ in ('point','line') else '修改后重新计算，Ctrl+Z 可撤销。');note.setWordWrap(True);layout.addWidget(note)
        error=QLabel();error.setWordWrap(True);layout.addWidget(error)
        buttons=QDialogButtonBox(QDialogButtonBox.StandardButton.Ok|QDialogButtonBox.StandardButton.Cancel);layout.addWidget(buttons)
        buttons.rejected.connect(dialog.reject)
        def accept():
            if self._roi_task_busy():error.setText('任务正在运行，请稍后重试。');return
            candidate=dict(roi);candidate.update({key:spin.value() for key,spin in fields.items()})
            next_id=self.roi_next_id
            cleaned=self._clean_roi_shapes([candidate])
            self.roi_next_id=next_id
            if not cleaned:error.setText('区域参数无效：线段端点不能重合，尺寸必须为正。');return
            result=cleaned[0]
            if create:self._add_roi_shape(result)
            else:
                target=next((i for i,r in enumerate(self.roi_shapes) if r['id']==roi['id']),None)
                if target is None:error.setText('原区域已移除，请重新选择。');return
                self.roi_shapes[target]=result
                self._invalidate_smart_roi_runtime_cache(topology=True,masks=True,reason='编辑ROI坐标')
                self._refresh_roi_ui(update=True)
            if typ=='point':self._roi_point_radius=result['radius']
            if typ=='line':self._roi_line_width=result['band_width']
            dialog.accept()
        buttons.accepted.connect(accept);dialog.exec()

    def open_rz_dialog(self):
        from .matrix_panel import blocked
        if blocked(self):
            return
        if self.df_raw is None or self._roi_task_busy():self._show_status('请先载入数据并等待当前任务结束。',5000);return
        existing=getattr(self,'_rz_dialog',None)
        if existing is not None:existing.raise_();return
        tx,ty,tz=self.get_final_transformed_data(self.df_raw)
        valid=np.isfinite(tx)&np.isfinite(ty)&np.isfinite(tz)&self.manual_mask
        if not valid.any():return
        center=((float(tx[valid].min())+float(tx[valid].max()))/2,(float(ty[valid].min())+float(ty[valid].max()))/2)
        revision=(self._df_version,tuple(self.transform_pipeline))
        dialog=QDialog(self);self._rz_dialog=dialog;dialog.setWindowTitle('Rz 角度校正');dialog.setMinimumWidth(470)
        layout=QVBoxLayout(dialog);heading=QLabel('Rz 角度校正');heading.setStyleSheet('font-size:16px; font-weight:600;');layout.addWidget(heading);form=QFormLayout();layout.addLayout(form)
        mode=NoWheelComboBox();mode.addItems(['输入角度','两点定向']);form.addRow('校正方式',mode)
        angle=NoWheelDoubleSpinBox();angle.setRange(-360,360);angle.setDecimals(6);angle.setSuffix(' °');angle.setObjectName('rzAngle');form.addRow('旋转角度',angle)
        origin=NoWheelComboBox();origin.addItems(['本次未删除有效点 XY 包围盒中心','当前坐标原点 (0,0)','自定义中心']);form.addRow('旋转中心',origin)
        cx=NoWheelDoubleSpinBox();cy=NoWheelDoubleSpinBox()
        for widget,value in ((cx,center[0]),(cy,center[1])):widget.setRange(-1e9,1e9);widget.setDecimals(6);widget.setValue(value)
        form.addRow('中心 X (mm)',cx);form.addRow('中心 Y (mm)',cy)
        point_panel=QWidget();point_form=QFormLayout(point_panel);coords=[]
        for label,value in [('起点 X',center[0]),('起点 Y',center[1]),('终点 X',center[0]+1),('终点 Y',center[1])]:
            widget=NoWheelDoubleSpinBox();widget.setRange(-1e9,1e9);widget.setDecimals(6);widget.setValue(value);coords.append(widget);point_form.addRow(label+' (mm)',widget)
        target=NoWheelComboBox();target.addItems(['对齐 X 轴','对齐 Y 轴']);point_form.addRow('目标方向',target)
        pick=QPushButton('到 XY 图依次点两点');point_form.addRow(pick);layout.addWidget(point_panel)
        policy=NoWheelComboBox();policy.addItems(['保留区域坐标，重新选择落入的测点','XY 几何区域随物料旋转']);form.addRow('已有 ROI',policy)
        note=QLabel('从 +Z 看向 XY，逆时针为正；只变换 XY，Z 不变。\n角度和本次中心坐标将写入 Recipe；不是每次上料自动识别边缘。');note.setWordWrap(True);layout.addWidget(note)
        preview=QLabel();preview.setWordWrap(True);preview.setObjectName('rzPreview');layout.addWidget(preview)
        buttons=QDialogButtonBox(QDialogButtonBox.StandardButton.Apply|QDialogButtonBox.StandardButton.Cancel);layout.addWidget(buttons)
        apply=buttons.button(QDialogButtonBox.StandardButton.Apply);apply.setText('应用校正')
        error=QLabel();error.setWordWrap(True);layout.addWidget(error);artists=[]
        def clear_preview():
            while artists:
                try:artists.pop().remove()
                except (ValueError,NotImplementedError):pass
        def update(*_):
            clear_preview();two=mode.currentIndex()==1;point_panel.setVisible(two);angle.setReadOnly(two)
            if two:
                x1,y1,x2,y2=[c.value() for c in coords];dx,dy=x2-x1,y2-y1
                if math.hypot(dx,dy)<1e-9:preview.setText('两点重合，无法定向。');apply.setEnabled(False);return
                value=((90*target.currentIndex()-math.degrees(math.atan2(dy,dx))+90)%180)-90
                with QSignalBlocker(angle):angle.setValue(value)
            apply.setEnabled(True);value=angle.value()
            preview.setText(f'预览：绕 ({cx.value():.6f}, {cy.value():.6f}) mm 旋转 {value:+.6f}°。\n现有 ROI 将'+('随物料旋转。' if policy.currentIndex() else '保持坐标不变，重新选点。'))
            if two:
                ax=self.canvas.ax_xy;ends=rotate_xy(np.array([x1,x2]),np.array([y1,y2]),value,cx.value(),cy.value())
                limits=ax.get_xlim(),ax.get_ylim()
                artists.extend(ax.plot([x1,x2],[y1,y2],color='#d97706',linestyle='--',marker='o',scalex=False,scaley=False))
                artists.extend(ax.plot(*ends,color='#2f6db0',linestyle=':',scalex=False,scaley=False))
                ax.set_xlim(limits[0]);ax.set_ylim(limits[1]);ax.figure.canvas.draw_idle()
        def origin_change():
            values=center if origin.currentIndex()==0 else (0.,0.)
            if origin.currentIndex()!=2:cx.setValue(values[0]);cy.setValue(values[1])
            cx.setEnabled(origin.currentIndex()==2);cy.setEnabled(origin.currentIndex()==2);update()
        points=[]
        def receive(x,y):
            points.append((x,y))
            if len(points)==2:
                for widget,value in zip(coords,points[0]+points[1]):widget.setValue(value)
                self.selection_mode='delete';self._rz_point_receiver=None;dialog.raise_();update()
            else:self._show_status('已选第一点，请在 XY 选择第二点。',5000)
        def begin_pick():
            points.clear();self.set_delete_selection_mode(show_message=False);self.selection_mode='rz_axis';self._rz_point_receiver=receive;apply.setEnabled(False);self._show_status('请在 XY 依次选择两个方向点。',10000)
        def accept():
            if self.selection_mode=='rz_axis':error.setText('请完成两点选择，或取消后重新校正。');return
            if self._roi_task_busy():error.setText('请等待当前任务结束。');return
            if revision!=(self._df_version,tuple(self.transform_pipeline)):error.setText('数据或姿态已变化，请关闭后重新打开校正。');return
            try:
                transformed=follow_rois(self.roi_shapes,angle.value(),cx.value(),cy.value()) if policy.currentIndex() else deepcopy(self.roi_shapes)
                action=rz_action(angle.value(),cx.value(),cy.value(),follow=bool(policy.currentIndex()))
            except ValueError as exc:error.setText(str(exc));return
            clear_preview();self.roi_shapes=transformed;self._append_transform(action);self._refresh_roi_ui(update=False);dialog.accept()
        def finish(*_):
            clear_preview();self._rz_dialog=None;self._rz_point_receiver=None
            if self.selection_mode=='rz_axis':self.selection_mode='delete'
            if not getattr(self,'_window_destroyed',False):self.canvas.ax_xy.figure.canvas.draw_idle()
            dialog.deleteLater()
        for widget in coords:widget.valueChanged.connect(update)
        for widget in (cx,cy,angle):widget.valueChanged.connect(update)
        mode.currentIndexChanged.connect(update);target.currentIndexChanged.connect(update);policy.currentIndexChanged.connect(update);origin.currentIndexChanged.connect(origin_change)
        pick.clicked.connect(begin_pick);apply.clicked.connect(accept);buttons.rejected.connect(dialog.reject);dialog.finished.connect(finish)
        origin_change();dialog.show()

    def _undo_rz_follow(self,action):
        if isinstance(action,str) and action.startswith('MARK2D('):
            from .image_recognition import decode_mark,mark_matrix
            definition=decode_mark(action)
            if definition.get('follow_rois',False):
                self.roi_shapes=transform_xy_rois(self.roi_shapes,np.linalg.inv(mark_matrix(definition['solution'])))
            return
        if isinstance(action,str) and action.startswith('RZ(') and action.endswith(',FOLLOW)'):
            degrees,cx,cy=parse_rz(action)
            self.roi_shapes=follow_rois(self.roi_shapes,-degrees,cx,cy)


    def open_height_flip_menu(self):
        if self.df_raw is None or self._roi_task_busy():
            self._show_status('请先载入数据并等待当前任务结束。',5000);return
        menu=QMenu(self)
        for text,action in [('仅 Z 正负反向（XY 不变）','FLIPZ'),('绕 X 轴翻面（Y 镜像 + Z 反向）','TURNOVER_X'),('绕 Y 轴翻面（X 镜像 + Z 反向）','TURNOVER_Y')]:
            item=menu.addAction(text)
            item.triggered.connect(lambda checked=False,value=action:self._apply_height_flip(value))
        menu.exec(self.btn_height_flip.mapToGlobal(self.btn_height_flip.rect().bottomLeft()))
        menu.deleteLater()

    def _apply_height_flip(self,action):
        if self._roi_task_busy() or self.df_raw is None:return
        from .pose_operations import HEIGHT_FLIPS
        if action not in HEIGHT_FLIPS:raise ValueError('未知高度翻面操作')
        if self.roi_shapes:
            choice=QMessageBox.question(self,'高度翻面与已有区域',
                '本操作以 Z=0 为基准将 Z 取负，不自动扣除厚度或归零。\n'
                '现有 ROI 保持坐标并重新选点；XZ/YZ 或残差区域可能需要重建。\n'
                '建议先校正姿态，再创建 ROI。是否继续？',
                QMessageBox.StandardButton.Yes|QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No)
            if choice!=QMessageBox.StandardButton.Yes:return
        self._append_transform(action)
        self._show_status('高度翻面完成：Z 已反向，原始数据未修改；旧厚度翻转行为保持不变。',10000)
