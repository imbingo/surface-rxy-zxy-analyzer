"""Deterministic Qt teardown for synchronous, isolated analysis workers."""


def dispose_analysis_windows(windows):
    """Destroy worker-owned widgets while QApplication is still alive.

    Closing only hides QWidget. Leaving native Matplotlib canvases and their
    timers to interpreter finalization can crash after run.json was written.
    This is for synchronous worker processes, never interactive GUI shutdown.
    The parent process retains its cancellation and inactivity time limits.
    """
    from PyQt6.QtCore import QCoreApplication, QEvent
    from PyQt6.QtWidgets import QApplication
    app = QApplication.instance()
    for window in windows:
        if not window.close():
            raise RuntimeError('分析子进程仍有后台任务，无法安全销毁窗口')
        raster = getattr(window, 'xy_raster', None)
        if raster is not None:
            raster.executor.shutdown(wait=True, cancel_futures=True)
        window.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    if app is not None:
        app.processEvents()
