"""Release closed analyzer windows between GUI tests.

QWidget.close() hides a window but does not destroy its child controls. Tests
create many independent main windows in one QApplication, unlike normal app
startup. Keeping closed windows alive makes global theme repolishing grow with
all prior tests and can time out in Qt's setStyleSheet on Windows.
"""
import sys
import pytest


@pytest.fixture(scope='session', autouse=True)
def keep_qapplication_alive():
    """Qt permits one QApplication: retain its Python owner for the full suite.

    GUI function tests otherwise drop the last strong reference between cases.
    Collecting the application/theme-manager cycle can tear down Qt underneath
    widgets created by the next case (a native Windows exit, without a traceback).
    The real launcher retains its application throughout app.exec().
    """
    import os
    os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
    from PyQt6.QtWidgets import QApplication
    app = QApplication.instance() or QApplication([])
    yield app


@pytest.fixture(autouse=True)
def dispose_closed_analyzer_windows():
    yield
    widgets = sys.modules.get('PyQt6.QtWidgets')
    if widgets is None:
        return
    app = widgets.QApplication.instance()
    if app is None:
        return
    from PyQt6.QtCore import QCoreApplication, QEvent
    for window in app.topLevelWidgets():
        # Do not delete a window whose close is deferred for a running worker.
        if (getattr(window, '_window_destroyed', False)
                and getattr(window, '_task_thread', None) is None
                and not getattr(window, '_retaining_threads', ())
                and not getattr(window, '_composite_running', False)):
            window.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    app.processEvents()
