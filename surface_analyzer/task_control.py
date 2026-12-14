"""Cooperative deadlines and cancellation shared by GUI and numeric jobs."""

import time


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
