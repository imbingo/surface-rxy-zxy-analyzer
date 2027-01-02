"""Bounded processing history; raw point clouds and fitted arrays are never copied."""
from collections import OrderedDict
from copy import deepcopy
import json
import hashlib
import time
from functools import wraps
from pathlib import Path
import numpy as np
from PyQt6.QtCore import QObject,QEvent,Qt,QSignalBlocker
from PyQt6.QtWidgets import (QApplication,QLineEdit,QTextEdit,QPlainTextEdit,
                            QAbstractSpinBox,QComboBox,QMessageBox)

FILTER_CONTROLS=('cb_filter','spin_k','spin_thresh','spin_sigma','spin_sigma_iter',
                 'cb_sigma_residual','spin_gaussian_sigma')
MAX_STEPS=32
BUDGET_BYTES=64*1024*1024


def history_input_boundary(function):
    """Ignore transient UI/point states while a file is being reconstructed."""
    @wraps(function)
    def wrapped(window,*args,**kwargs):
        before=window.df_raw
        window._history_loading=getattr(window,'_history_loading',0)+1
        try:
            return function(window,*args,**kwargs)
        finally:
            window._history_loading-=1
            if not window._history_loading and window.df_raw is not before:
                window._history_df_id=None
                window._history_sync(record=False, input_stamp=kwargs.get('_history_stamp'))
    return wrapped


def state(window):
    return dict(transform=tuple(window.transform_pipeline),roi=window._clean_roi_shapes(window.roi_shapes),
                roi_enabled=window.roi_enabled,roi_next_id=window.roi_next_id,
                mask=window.manual_mask,operations=window._clean_manual_delete_operations(window.manual_delete_operations),
                filter=tuple(getattr(window,n).currentIndex() if n.startswith('cb_')
                             else getattr(window,n).value() for n in FILTER_CONTROLS))


def equal(a,b):
    return (all(a[k]==b[k] for k in ('transform','roi','roi_enabled','operations','filter'))
            and (a['mask'] is b['mask'] or np.array_equal(a['mask'],b['mask'])))


def label(a,b):
    changes=[]
    if a['transform']!=b['transform']:changes.append('姿态变换')
    if a['roi']!=b['roi'] or a['roi_enabled']!=b['roi_enabled']:changes.append('ROI')
    if a['filter']!=b['filter']:changes.append('滤波')
    if a['operations']!=b['operations'] or (a['mask'] is not b['mask'] and not np.array_equal(a['mask'],b['mask'])):
        count=abs(int(np.count_nonzero(a['mask']))-int(np.count_nonzero(b['mask'])))
        changes.append(f'删点（{count:,} 点）')
    return '、'.join(changes) or '处理设置'


class ProcessingHistory:
    def __init__(self,current):
        self.current=current
        self.undo=[]
        self.redo=[]


class ProcessingHistoryMixin:
    def _show_processing_shortcuts(self):
        QMessageBox.information(self,'快捷键',
            'Ctrl+Z：撤销主控处理\nCtrl+Y / Ctrl+Shift+Z：重做\n'
            'Ctrl+O：导入数据\nCtrl+S：保存工作组\n'
            'Delete：删除当前框选测点\n'
            'Esc：取消框选／点查询或还原四视图\nF：绘图区适应窗口\n\n'
            '输入框内优先使用文字编辑快捷键。\n'
            '处理历史最多每文件 32 步，共享 64 MiB 预算；超限淘汰最早历史。\n'
            '历史仅在本次会话保留；重新载入 Recipe、重置工作区会清空当前历史。')

    def _history_sync(self,record=True, *, input_stamp=None):
        if (getattr(self,'_history_restoring',False) or self.df_raw is None
                or getattr(self,'_automation_mode',False) or getattr(self,'_history_loading',0)):return
        current=state(self)
        if not hasattr(self,'_processing_histories'):self._processing_histories=OrderedDict()
        if getattr(self,'_history_df_id',None)!=id(self.df_raw):
            recipe=self._workspace_file_recipe()
            path=self.import_info.get('source_path')
            stamp = input_stamp
            if stamp is None and path:
                try:
                    stat = Path(path).stat()
                    stamp = (stat.st_size, stat.st_mtime_ns)
                except OSError:
                    pass
            inputs={k:recipe.get(k) for k in ('input','units','column_mapping','large_file','derived_columns','worksheet')}
            signature=hashlib.sha256()
            for chunk in json.JSONEncoder(sort_keys=True,default=str).iterencode(inputs):
                signature.update(chunk.encode('utf-8'))
            key=(str(path) if path else id(self.df_raw),stamp,len(self.df_raw),signature.hexdigest())
            self._history_df_id=id(self.df_raw);self._history_key=key
            previous=self._processing_histories.get(key)
            if previous is None or not equal(previous.current,current):
                self._processing_histories[key]=ProcessingHistory(current)
            else:previous.current=current
            self._processing_histories.move_to_end(key)
            while len(self._processing_histories)>24:self._processing_histories.popitem(last=False)
        history=self._processing_histories[self._history_key]
        if not equal(history.current,current):
            if record:
                history.undo.append((label(history.current,current),history.current,time.monotonic_ns()))
                history.redo.clear()
                history.undo=history.undo[-MAX_STEPS:]
            history.current=current
        self._trim_processing_history()
        self._sync_history_actions()

    def _trim_processing_history(self):
        def size():
            seen=set();total=0
            for h in self._processing_histories.values():
                for s in [h.current]+[e[1] for e in h.undo+h.redo]:
                    mask=s['mask']
                    if mask is not None and id(mask) not in seen:
                        total+=mask.nbytes;seen.add(id(mask))
                    total+=len(repr({k:v for k,v in s.items() if k!='mask'}))*2
            return total
        while size()>BUDGET_BYTES:
            candidates=[(stack[0][2],stack) for h in self._processing_histories.values()
                        for stack in (h.undo,h.redo) if stack]
            if candidates:min(candidates,key=lambda x:x[0])[1].pop(0)
            elif len(self._processing_histories)>1:
                key=next(k for k in self._processing_histories if k!=self._history_key)
                del self._processing_histories[key]
            else:break # one current point mask is required even with no history

    def _history_clear_current(self):
        if hasattr(self,'_processing_histories'):
            self._processing_histories.pop(getattr(self,'_history_key',None),None)
        self._history_df_id=None
        self._history_sync(record=False)

    def _current_history(self):
        if self.df_raw is None:return None
        return getattr(self,'_processing_histories',{}).get(getattr(self,'_history_key',None))

    def _processing_history_busy(self):
        return bool(getattr(self,'_task_thread',None) or getattr(self,'_pending_sigma_reanalysis',False)
                    or getattr(self,'_workspace_append_queue',None) or getattr(self,'_workspace_append_inflight',None)
                    or getattr(self,'_workspace_switching',False) or getattr(self,'_history_loading',0)
                    or getattr(self,'_history_restoring',False))

    def _sync_history_actions(self):
        h=self._current_history()
        for name,stack in (('action_processing_undo',h.undo if h else []),('action_processing_redo',h.redo if h else [])):
            panel=getattr(self,'matrix_panel',None)
            if panel is not None and self.df_raw is None:
                stack=panel._shifts if name.endswith('undo') else panel._redone
            action=getattr(self,name,None)
            if action:
                verb='撤销' if name.endswith('undo') else '重做'
                action.setText(verb+('：'+stack[-1][0] if stack else '')+('\tCtrl+Z' if verb=='撤销' else '\tCtrl+Y'))
                action.setEnabled(bool(stack) and not self._processing_history_busy())

        if hasattr(self,'_sync_image_location'):self._sync_image_location()

    def undo_processing(self):self._move_processing_history(False)
    def redo_processing(self):self._move_processing_history(True)

    def _move_processing_history(self,redo):
        if self._processing_history_busy():
            self._show_status('正在计算或切换文件，请完成后再撤销／重做。',4000);return
        if self.tabs.currentIndex()!=0:
            self._show_status('处理撤销／重做适用于单层主控；请先返回单层页面。',4000);return
        panel=getattr(self,'matrix_panel',None)
        if panel is not None and self.df_raw is None:
            panel.undo_shift(redo)
            return
        h=self._current_history();stack=(h.redo if redo else h.undo) if h else []
        if not stack:self._show_status('没有可'+('重做' if redo else '撤销')+'的处理操作。',3000);return
        description,target,_=stack[-1]
        old=h.current
        self._history_restoring=True
        try:
            self._restore_processing_state(target)
        except Exception as exc:
            self._restore_processing_state(old)
            self._show_status(f'恢复处理设置失败：{exc}',8000)
            return
        finally:self._history_restoring=False
        stack.pop();(h.undo if redo else h.redo).append((description,old,time.monotonic_ns()))
        h.current=state(self);self._sync_history_actions()
        self._show_status(('已重做：' if redo else '已撤销：')+description,6000)

    def _restore_processing_state(self,s):
        controls=[getattr(self,n) for n in FILTER_CONTROLS]+[self.chk_roi_enable]
        blockers=[QSignalBlocker(w) for w in controls]
        self.transform_pipeline=list(s['transform'])
        self.roi_shapes=deepcopy(s['roi']);self.roi_enabled=s['roi_enabled'];self.roi_next_id=s['roi_next_id']
        self.manual_mask=s['mask'];self.manual_delete_operations=deepcopy(s['operations'])
        self._manual_delete_mask_history=[]
        for name,value in zip(FILTER_CONTROLS,s['filter']):
            w=getattr(self,name);w.setCurrentIndex(value) if name.startswith('cb_') else w.setValue(value)
        self.chk_roi_enable.setChecked(self.roi_enabled)
        del blockers
        self.pending_delete_operation=None;self.temp_selected_mask=np.zeros(len(self.df_raw),dtype=bool)
        self._sigma_async_result=self._spatial_async_result=None
        self._invalidate_smart_roi_runtime_cache(topology=True,masks=True,reason='撤销／重做处理')
        self._sync_filter_enabled();self._refresh_roi_ui(update=False)
        self.update_analysis()

    def _cancel_processing_interaction(self):
        if self._processing_history_busy():return
        self.cancel_temp_selection()
        if getattr(self,'_image_location_preview',None):self._invalidate_image_location_preview()
        if self.btn_point_query.isChecked():self.btn_point_query.setChecked(False)
        self.set_delete_selection_mode(show_message=False)
        self._restore_plot_grid()
        self._show_status('已取消当前框选／点查询交互。',3000)


class ProcessingKeys(QObject):
    """Let native text/spin-box undo and dialog shortcuts keep their ownership."""
    def __init__(self,window):
        super().__init__(window);self.window=window
        QApplication.instance().installEventFilter(self)

    def eventFilter(self,obj,event):
        if ((event.type() == QEvent.Type.KeyRelease and event.key() == Qt.Key.Key_Control)
                or (event.type() == QEvent.Type.WindowDeactivate and obj is self.window)):
            if not self.window.btn_point_query.isChecked():
                self.window._clear_projection_hover(draw=True)
            return False
        if event.type() not in (QEvent.Type.KeyPress,QEvent.Type.ShortcutOverride):return False
        w=self.window;app=QApplication.instance()
        if app.activeWindow() is not w:return False
        focus=app.focusWidget()
        node=focus
        while node is not None and node is not w:
            if isinstance(node,(QLineEdit,QTextEdit,QPlainTextEdit,QAbstractSpinBox,QComboBox)):return False
            node=node.parentWidget()
        mods=event.modifiers();key=event.key()
        action=None
        if mods==Qt.KeyboardModifier.ControlModifier and key==Qt.Key.Key_Z:action=w.undo_processing
        elif (mods==Qt.KeyboardModifier.ControlModifier and key==Qt.Key.Key_Y) or (mods==(Qt.KeyboardModifier.ControlModifier|Qt.KeyboardModifier.ShiftModifier) and key==Qt.Key.Key_Z):action=w.redo_processing
        elif mods==Qt.KeyboardModifier.NoModifier and key==Qt.Key.Key_Escape:action=w._cancel_processing_interaction
        elif mods==Qt.KeyboardModifier.NoModifier and key==Qt.Key.Key_Delete:
            mask=getattr(w,'temp_selected_mask',None)
            if mask is not None and bool(np.any(mask)) and not w._processing_history_busy():
                action=w.apply_manual_deletion
        elif mods==Qt.KeyboardModifier.NoModifier and key==Qt.Key.Key_F and focus is not None:
            node=focus
            while node is not None and node is not w:
                if node is w.canvas:action=w._fit_all_plot_views;break
                node=node.parentWidget()
        if action:
            event.accept()
            if event.type()==QEvent.Type.KeyPress:action()
            return True
        return False
