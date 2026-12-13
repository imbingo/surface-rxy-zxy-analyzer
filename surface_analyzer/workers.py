"""Reusable Qt workers for long-running analyzer operations."""

from __future__ import annotations

import hashlib
import multiprocessing
import queue as queue_mod
import threading
import time
from pathlib import Path

from PyQt6.QtCore import QObject, QEventLoop, QThread, pyqtSignal, pyqtSlot
from PyQt6.QtWidgets import QProgressDialog


class TaskCancelled(RuntimeError):
    """Raised by a cooperative worker when the user cancels a task."""


class TaskTimedOut(TimeoutError):
    """Raised when a worker or isolated subprocess exceeds its deadline."""


def check_task_control(cancel_event=None, deadline=None, stage=''):
    """Raise TaskCancelled or TaskTimedOut if execution should stop."""
    if cancel_event is not None and cancel_event.is_set():
        raise TaskCancelled()
    if deadline is not None and time.monotonic() >= float(deadline):
        detail = f"（阶段：{stage}）" if stage else ""
        raise TaskTimedOut(f"操作超时{detail}")


class FunctionWorker(QObject):
    """Run ``fn(progress, cancel_event)`` in a QThread with stage/elapsed/timeout tracking."""

    progress = pyqtSignal(int, str)
    succeeded = pyqtSignal(object)
    failed = pyqtSignal(str)
    cancelled = pyqtSignal()
    finished = pyqtSignal()

    def __init__(self, fn, deliver_result_when_cancelled=False, timeout_s=None):
        super().__init__()
        self._fn = fn
        self._deliver_result_when_cancelled = bool(deliver_result_when_cancelled)
        self._timeout_s = float(timeout_s) if timeout_s is not None and float(timeout_s) > 0 else None
        self.cancel_event = threading.Event()
        self.timeout_event = threading.Event()
        self.started_at = 0.0
        self.elapsed_s = 0.0
        self.stage = ''
        self.last_progress = 0
        self._timer = None

    def _emit_progress(self, value, message=''):
        pct = max(0, min(100, int(value)))
        self.last_progress = pct
        if message:
            self.stage = str(message)
        self.progress.emit(pct, str(message))

    def _on_timeout(self):
        self.timeout_event.set()
        self.cancel_event.set()

    @pyqtSlot()
    def run(self):
        self.started_at = time.monotonic()
        if self._timeout_s is not None:
            self._timer = threading.Timer(self._timeout_s, self._on_timeout)
            self._timer.daemon = True
            self._timer.start()
        try:
            result = self._fn(self._emit_progress, self.cancel_event)
            self.elapsed_s = time.monotonic() - self.started_at
            if self.timeout_event.is_set():
                stage_note = f"（阶段：{self.stage}）" if self.stage else ""
                self.failed.emit(f"任务超时（超过 {self._timeout_s:.1f}s{stage_note}）")
            elif self.cancel_event.is_set() and not self._deliver_result_when_cancelled:
                self.cancelled.emit()
            else:
                self.succeeded.emit(result)
        except TaskTimedOut as exc:
            self.elapsed_s = time.monotonic() - self.started_at
            self.failed.emit(str(exc) or f"任务超时（耗时 {self.elapsed_s:.1f}s）")
        except TaskCancelled:
            self.elapsed_s = time.monotonic() - self.started_at
            if self.timeout_event.is_set():
                stage_note = f"（阶段：{self.stage}）" if self.stage else ""
                self.failed.emit(f"任务超时（超过 {self._timeout_s:.1f}s{stage_note}）")
            else:
                self.cancelled.emit()
        except Exception as exc:
            self.elapsed_s = time.monotonic() - self.started_at
            if self.timeout_event.is_set():
                stage_note = f"（阶段：{self.stage}）" if self.stage else ""
                self.failed.emit(f"任务超时（超过 {self._timeout_s:.1f}s{stage_note}）")
            else:
                self.failed.emit(str(exc))
        finally:
            if self._timer is not None:
                self._timer.cancel()
                self._timer = None
            self.elapsed_s = time.monotonic() - self.started_at
            self.finished.emit()

    @pyqtSlot()
    def cancel(self):
        """Thread-safe cancellation trigger. Prefer calling cancel_event.set() directly across threads."""
        self.cancel_event.set()


def _subprocess_entry(fn, args, kwargs, result_queue, child_progress=False):
    try:
        options=dict(kwargs or {})
        if child_progress:
            def report(value,message):
                try:result_queue.put_nowait(('progress',(int(value),str(message))))
                except queue_mod.Full:pass
            options['progress']=report
        value = fn(*args, **options)
        result_queue.put(('ok', value))
    except Exception as exc:
        result_queue.put(('err', f"{type(exc).__name__}: {exc}"))


def _terminate_process_safely(proc):
    if not proc.is_alive():
        return
    try:
        proc.terminate()
        proc.join(0.5)
    except Exception:
        pass
    if proc.is_alive():
        try:
            proc.kill()
            proc.join(0.5)
        except Exception:
            pass


def run_in_subprocess(fn, args=(), kwargs=None, *, timeout_s=60.0, cancel_event=None,
                      progress=None, stage='后台独立进程', poll_interval=0.05, child_progress=False):
    """Run non-cooperatively cancelable compute or blocking I/O in an isolated subprocess."""
    ctx = multiprocessing.get_context('spawn')
    result_queue = ctx.Queue(maxsize=32 if child_progress else 1)
    proc = ctx.Process(target=_subprocess_entry, args=(fn, args, kwargs or {}, result_queue, child_progress), daemon=True)
    started = time.monotonic()
    deadline = (started + float(timeout_s)) if timeout_s is not None and float(timeout_s) > 0 else None
    proc.start()
    last_value,last_message=5,stage
    try:
        while True:
            if cancel_event is not None and cancel_event.is_set():
                _terminate_process_safely(proc)
                raise TaskCancelled()
            if deadline is not None and time.monotonic() >= deadline:
                elapsed = time.monotonic() - started
                _terminate_process_safely(proc)
                raise TaskTimedOut(f"{stage}超时（超过 {float(timeout_s):.1f}s，已运行 {elapsed:.1f}s）")
            try:
                status, payload = result_queue.get(timeout=poll_interval)
                if status=='progress':
                    last_value,last_message=payload
                    if progress is not None:progress(last_value,last_message)
                    continue
                proc.join(0.5)
                if status == 'ok':
                    return payload
                raise RuntimeError(str(payload))
            except queue_mod.Empty:
                if not proc.is_alive():
                    try:
                        status, payload = result_queue.get_nowait()
                        if status=='progress':
                            last_value,last_message=payload
                            if progress is not None:progress(last_value,last_message)
                            continue
                        if status == 'ok':
                            return payload
                        raise RuntimeError(str(payload))
                    except queue_mod.Empty:
                        code = proc.exitcode
                        raise RuntimeError(f"{stage}子进程异常退出（exitcode={code}）")
                if progress is not None:
                    elapsed = time.monotonic() - started
                    progress(last_value if child_progress else 50, f"{last_message}（已耗时 {elapsed:.1f}s）")
    finally:
        if proc.is_alive():
            _terminate_process_safely(proc)
        try:
            result_queue.close()
            result_queue.join_thread()
        except Exception:
            pass


def sha256_file(path, progress=None, cancel_event=None, chunk_size=4 * 1024 * 1024, deadline=None):
    """Hash a file with cooperative cancellation, deadline checks, and percentage progress."""
    source = Path(path)
    check_task_control(cancel_event, deadline, stage=f"校验 {source.name}")
    total = max(1, source.stat().st_size)
    consumed = 0
    started = time.monotonic()
    digest = hashlib.sha256()
    with source.open("rb") as stream:
        while True:
            check_task_control(cancel_event, deadline, stage=f"校验 {source.name}")
            block = stream.read(chunk_size)
            if not block:
                break
            digest.update(block)
            consumed += len(block)
            check_task_control(cancel_event, deadline, stage=f"校验 {source.name}")
            if progress is not None:
                elapsed = time.monotonic() - started
                progress(min(100, int(consumed * 100 / total)),
                         f"正在校验 {source.name}（{consumed / (1024 * 1024):.1f} / {total / (1024 * 1024):.1f} MB · {elapsed:.1f}s）")
    if progress is not None:
        elapsed = time.monotonic() - started
        progress(100, f"校验完成 {source.name}（耗时 {elapsed:.1f}s）")
    return digest.hexdigest()


def _run_dialog_worker(parent, title, label_text, fn, *, modal=False, min_duration=200,
                       timeout_s=None, error_cls=RuntimeError):
    """Run ``fn(progress, cancel_event)`` off the GUI thread with immediate cancel and single cleanup."""
    dialog = QProgressDialog(label_text, '取消', 0, 100, parent)
    if modal:
        from PyQt6.QtCore import Qt
        dialog.setWindowModality(Qt.WindowModality.WindowModal)
    dialog.setWindowTitle(title)
    dialog.setMinimumDuration(int(min_duration))
    dialog.setAutoClose(False)
    dialog.setAutoReset(False)
    state = {'value': None, 'error': '', 'cancelled': False, 'cleaned': False, 'active': True}
    thread = QThread()
    worker = FunctionWorker(fn, timeout_s=timeout_s)
    worker.moveToThread(thread)
    loop = QEventLoop(parent)

    def _request_cancel():
        # Set thread-safe threading.Event directly from the UI thread; never queue onto the busy worker thread.
        worker.cancel_event.set()
        if state['active']:
            try:
                dialog.setLabelText("正在取消，请稍候…")
            except RuntimeError:
                pass

    def _on_progress(value, message):
        if not state['active']:
            return
        try:
            dialog.setValue(max(0, min(100, int(value))))
            if message:
                dialog.setLabelText(str(message))
        except RuntimeError:
            pass

    def _cleanup_once():
        if state['cleaned']:
            return
        state['cleaned'] = True
        state['active'] = False
        try:
            dialog.close()
        except RuntimeError:
            pass
        worker.deleteLater()
        thread.deleteLater()
        if loop.isRunning():
            loop.quit()

    worker.progress.connect(_on_progress)
    worker.succeeded.connect(lambda value: state.update(value=value))
    worker.failed.connect(lambda error: state.update(error=error))
    worker.cancelled.connect(lambda: state.update(cancelled=True))
    worker.finished.connect(thread.quit)
    thread.finished.connect(_cleanup_once)
    dialog.canceled.connect(_request_cancel)
    thread.started.connect(worker.run)
    thread.start()
    if thread.isRunning():
        loop.exec()
    _cleanup_once()
    if state['cancelled']:
        raise TaskCancelled()
    if state['error']:
        raise error_cls(state['error'])
    return state['value']


def sha256_file_dialog(parent, path, *, timeout_s=None):
    """Compute SHA-256 off the GUI thread while showing a cancellable dialog."""
    deadline = (time.monotonic() + float(timeout_s)) if timeout_s is not None and float(timeout_s) > 0 else None
    return _run_dialog_worker(
        parent,
        "文件完整性校验",
        "正在计算源文件 SHA-256…",
        lambda progress, cancel: sha256_file(path, progress, cancel, deadline=deadline),
        modal=False,
        min_duration=250,
        timeout_s=timeout_s,
        error_cls=RuntimeError,
    )


def run_cancelable_dialog(parent, title, fn, *, modal=False, timeout_s=None):
    """Synchronous caller interface with computation off the Qt UI thread."""
    return _run_dialog_worker(
        parent,
        title,
        title,
        fn,
        modal=modal,
        min_duration=200,
        timeout_s=timeout_s,
        error_cls=ValueError,
    )
