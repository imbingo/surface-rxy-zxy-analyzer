"""Bounded startup timing and thread-safe watchdog diagnostics, with no Qt dependency.

Technical limitation:
    The Python watchdog thread uses ``sys._current_frames()`` and therefore
    requires the GIL to sample thread stacks. It cannot capture a stack while
    the main thread is stuck inside a native C/C++ call that never releases
    the GIL. Native crashes (SIGSEGV/SIGABRT) are still handled by
    ``faulthandler.enable()`` when not already enabled by another caller.
"""
from datetime import timedelta
import faulthandler
import os
import re
import sys
import threading
import time
import traceback
from pathlib import Path

MAX_STARTUP_LOGS = 20
_LOG_PID_RE = re.compile(r'^startup-(\d+)\.log$')


def default_log_dir() -> Path:
    return Path(
        os.environ.get('LOCALAPPDATA', Path.home() / 'AppData' / 'Local')
    ) / 'SurfaceRxyZxyAnalyzer' / 'logs'


def _pid_is_running(pid: int) -> bool:
    if pid <= 0:
        return False
    if pid == os.getpid():
        return True
    if os.name != 'posix':
        return False
    try:
        os.kill(pid, 0)
        return True
    except PermissionError:
        return True
    except OSError:
        return False


def _prune_old_logs(root: Path, keep: int = MAX_STARTUP_LOGS, current_path: Path | None = None) -> None:
    try:
        now = time.time()
        candidates = []
        for entry in root.glob('startup-*.log'):
            if current_path is not None and entry == current_path:
                continue
            try:
                st = entry.stat()
            except OSError:
                continue
            candidates.append((st.st_mtime, entry))
        candidates.sort(key=lambda item: item[0], reverse=True)
        for mtime, stale in candidates[max(0, keep - 1):]:
            # Avoid deleting logs recently touched by concurrent launches or live PIDs.
            if now - mtime < 60.0:
                continue
            match = _LOG_PID_RE.match(stale.name)
            if match and _pid_is_running(int(match.group(1))):
                continue
            try:
                stale.unlink()
            except OSError:
                pass
    except OSError:
        pass


def _format_all_thread_stacks(exclude_tid: int) -> str:
    """Capture and format Python stacks without touching linecache/filesystem."""
    frames = sys._current_frames()
    try:
        lines = []
        for tid, frame in frames.items():
            if tid == exclude_tid:
                continue
            lines.append(f'Thread {hex(tid)} (most recent call first):')
            for f, lineno in traceback.walk_stack(frame):
                code = f.f_code
                lines.append(f'  File "{code.co_filename}", line {lineno} in {code.co_name}')
        return '\n'.join(lines)
    finally:
        # Release all frame references immediately.
        del frames


class StartupTrace:
    def __init__(self, notify=lambda message: None, *, directory=None, timeout=15):
        self.notify = notify
        self.timeout = float(timeout)
        self.begin = self.previous = time.monotonic()
        self.current = '启动诊断'
        self.stream = None
        self.closed = False
        self.path = None
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._stage_seq = 0
        self._stage_start = self.begin
        self._last_dump_at = None
        self._watchdog = None
        self._owns_faulthandler = False
        try:
            root = Path(directory) if directory is not None else default_log_dir()
            root.mkdir(parents=True, exist_ok=True)
            self.path = root / f'startup-{os.getpid()}.log'
            self.stream = self.path.open('w', encoding='utf-8', buffering=1)
            from .version import APP_VERSION, SOURCE_COMMIT
            self.stream.write(f'{APP_VERSION} source={SOURCE_COMMIT} pid={os.getpid()}\n')
            self.stream.flush()
            _prune_old_logs(root, current_path=self.path)
            try:
                if not faulthandler.is_enabled():
                    faulthandler.enable(file=self.stream, all_threads=True)
                    self._owns_faulthandler = True
            except (OSError, ValueError, RuntimeError):
                pass
        except OSError:
            pass
        if self.stream is not None and self.timeout > 0:
            self._watchdog = threading.Thread(
                target=self._watch_loop, name='startup-watchdog', daemon=True)
            self._watchdog.start()
        self.mark(self.current)

    def _write_locked(self, text: str) -> None:
        if self.stream is not None and not self.closed:
            try:
                self.stream.write(text + '\n')
                self.stream.flush()
            except (OSError, ValueError):
                pass

    def _capture_stacks(self, exclude_tid: int) -> str:
        return _format_all_thread_stacks(exclude_tid)

    def _watch_loop(self) -> None:
        watch_tid = threading.get_ident()
        try:
            while True:
                with self._cond:
                    if self.closed or self.stream is None:
                        return
                    base = self._last_dump_at if self._last_dump_at is not None else self._stage_start
                    remaining = (base + self.timeout) - time.monotonic()
                    if remaining > 0:
                        self._cond.wait(timeout=remaining)
                        continue
                    seq = self._stage_seq
                    stage_name = self.current
                # Capture and format stacks OUTSIDE the lock so mark()/close() never block.
                try:
                    stack_text = self._capture_stacks(watch_tid)
                except Exception:
                    stack_text = ''
                now = time.monotonic()
                with self._cond:
                    if self.closed or self.stream is None:
                        return
                    if self._stage_seq != seq:
                        continue
                    header = f'Timeout ({timedelta(seconds=self.timeout)})! stage={stage_name}'
                    payload = f'{header}\n{stack_text}' if stack_text else header
                    self._write_locked(payload)
                    self._last_dump_at = now
        except Exception:
            # Diagnostic watchdog failures must never disrupt the application.
            return

    def mark(self, message):
        now = time.monotonic()
        with self._cond:
            if self.closed:
                return
            self._write_locked(
                f'{now - self.begin:.3f}s END {self.current} elapsed={now - self.previous:.3f}s')
            self.current = str(message)
            self.previous = now
            self._stage_start = now
            self._last_dump_at = None
            self._stage_seq += 1
            self._write_locked(f'{now - self.begin:.3f}s BEGIN {self.current}')
            self._cond.notify_all()
        try:
            self.notify(self.current)
        except Exception:
            pass

    def close(self, error=None):
        now = time.monotonic()
        err_text = ''
        if error is not None:
            try:
                err_text = ''.join(traceback.format_exception(type(error), error, error.__traceback__))
            except Exception:
                err_text = f'{type(error).__name__}: {error}'
        with self._cond:
            if self.closed:
                return
            status = 'FAILED' if error else 'READY'
            self._write_locked(
                f'{now - self.begin:.3f}s {status} stage={self.current} elapsed={now - self.previous:.3f}s')
            if err_text:
                self._write_locked(err_text)
            self.closed = True
            if self._owns_faulthandler:
                try:
                    faulthandler.disable()
                except (OSError, ValueError, RuntimeError):
                    pass
                self._owns_faulthandler = False
            if self.stream is not None:
                try:
                    self.stream.close()
                except OSError:
                    pass
                self.stream = None
            self._cond.notify_all()
        if self._watchdog is not None and self._watchdog.is_alive():
            self._watchdog.join(timeout=0.05)
