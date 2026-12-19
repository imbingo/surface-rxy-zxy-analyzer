"""Bounded startup timing and native watchdog diagnostics, with no Qt dependency."""
import faulthandler
import os
import time
import traceback
from pathlib import Path


class StartupTrace:
    def __init__(self, notify=lambda message: None, *, directory=None, timeout=15):
        self.notify = notify
        self.timeout = timeout
        self.begin = self.previous = time.monotonic()
        self.current = '启动诊断'
        self.stream = None
        self.armed = False
        self.closed = False
        self.path = None
        try:
            root = Path(directory) if directory is not None else Path(
                os.environ.get('LOCALAPPDATA', Path.home() / 'AppData' / 'Local')
            ) / 'SurfaceRxyZxyAnalyzer' / 'logs'
            root.mkdir(parents=True, exist_ok=True)
            self.path = root / f'startup-{os.getpid()}.log'
            self.stream = self.path.open('w', encoding='utf-8', buffering=1)
            from .version import APP_VERSION, SOURCE_COMMIT
            self.stream.write(f'{APP_VERSION} source={SOURCE_COMMIT} pid={os.getpid()}\n')
        except OSError:
            pass
        self.mark(self.current)

    def _write(self, text):
        if self.stream is not None:
            try:
                self.stream.write(text + '\n')
                self.stream.flush()
            except (OSError, ValueError):
                pass

    def mark(self, message):
        if self.closed:
            return
        now = time.monotonic()
        self._write(f'{now-self.begin:.3f}s END {self.current} elapsed={now-self.previous:.3f}s')
        self.current = str(message)
        self.previous = now
        self._write(f'{now-self.begin:.3f}s BEGIN {self.current}')
        if self.stream is not None:
            try:
                faulthandler.dump_traceback_later(self.timeout, repeat=True, file=self.stream)
                self.armed = True
            except (OSError, ValueError, RuntimeError):
                pass
        self.notify(self.current)

    def close(self, error=None):
        if self.closed:
            return
        self._write(f'{time.monotonic()-self.begin:.3f}s '+('FAILED' if error else 'READY')+
                    f' stage={self.current} elapsed={time.monotonic()-self.previous:.3f}s')
        if error is not None:
            self._write(''.join(traceback.format_exception(type(error), error, error.__traceback__)))
        if self.armed:
            faulthandler.cancel_dump_traceback_later()
        self.closed = True
        if self.stream is not None:
            try:
                self.stream.close()
            except OSError:
                pass
