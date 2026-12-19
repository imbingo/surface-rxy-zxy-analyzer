"""Bounded startup timing and thread-safe watchdog diagnostics, with no Qt dependency."""
from datetime import timedelta
import faulthandler
import os
import sys
import threading
import time
import traceback
from pathlib import Path

MAX_STARTUP_LOGS = 20


def default_log_dir() -> Path:
    return Path(
        os.environ.get('LOCALAPPDATA', Path.home() / 'AppData' / 'Local')
    ) / 'SurfaceRxyZxyAnalyzer' / 'logs'


def _prune_old_logs(root: Path, keep: int = MAX_STARTUP_LOGS) -> None:
    try:
        logs = sorted(
            root.glob('startup-*.log'),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        for stale in logs[keep:]:
            try:
                stale.unlink()
            except OSError:
                pass
    except OSError:
        pass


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
        self._stop_event = threading.Event()
        self._stage_seq = 0
        self._watchdog = None
        self._faulthandler_enabled = False
        try:
            root = Path(directory) if directory is not None else default_log_dir()
            root.mkdir(parents=True, exist_ok=True)
            self.path = root / f'startup-{os.getpid()}.log'
            self.stream = self.path.open('w', encoding='utf-8', buffering=1)
            from .version import APP_VERSION, SOURCE_COMMIT
            self.stream.write(f'{APP_VERSION} source={SOURCE_COMMIT} pid={os.getpid()}\n')
            self.stream.flush()
            _prune_old_logs(root)
            try:
                faulthandler.enable(file=self.stream, all_threads=True)
                self._faulthandler_enabled = True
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

    def _watch_loop(self) -> None:
        watch_tid = threading.get_ident()
        while not self._stop_event.wait(self.timeout):
            with self._lock:
                if self.closed or self.stream is None:
                    return
                elapsed = time.monotonic() - self.previous
                if elapsed < self.timeout * 0.9:
                    continue
                frames = sys._current_frames()
                lines = [f'Timeout ({timedelta(seconds=self.timeout)})! stage={self.current}']
                for tid, frame in frames.items():
                    if tid == watch_tid:
                        continue
                    lines.append(f'Thread {hex(tid)} (most recent call first):')
                    lines.extend(line.rstrip('\n') for line in traceback.format_stack(frame))
                self._write_locked('\n'.join(lines))

    def mark(self, message):
        with self._lock:
            if self.closed:
                return
            now = time.monotonic()
            self._write_locked(
                f'{now - self.begin:.3f}s END {self.current} elapsed={now - self.previous:.3f}s')
            self.current = str(message)
            self.previous = now
            self._stage_seq += 1
            self._write_locked(f'{now - self.begin:.3f}s BEGIN {self.current}')
        self.notify(self.current)

    def close(self, error=None):
        self._stop_event.set()
        with self._lock:
            if self.closed:
                return
            now = time.monotonic()
            status = 'FAILED' if error else 'READY'
            self._write_locked(
                f'{now - self.begin:.3f}s {status} stage={self.current} elapsed={now - self.previous:.3f}s')
            if error is not None:
                self._write_locked(
                    ''.join(traceback.format_exception(type(error), error, error.__traceback__)))
            self.closed = True
            if self._faulthandler_enabled:
                try:
                    faulthandler.disable()
                except (OSError, ValueError, RuntimeError):
                    pass
                self._faulthandler_enabled = False
            if self.stream is not None:
                try:
                    self.stream.close()
                except OSError:
                    pass
                self.stream = None
        if self._watchdog is not None and self._watchdog.is_alive():
            self._watchdog.join(timeout=0.2)
