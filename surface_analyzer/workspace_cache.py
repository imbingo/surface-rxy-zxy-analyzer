"""Bounded, process-local snapshots for recently viewed workspace files."""
from collections import OrderedDict

import numpy as np
import pandas as pd


def snapshot_bytes(value, seen=None):
    """Count unique array/frame storage conservatively, including container members."""
    if seen is None:
        seen = set()
    if id(value) in seen:
        return 0
    seen.add(id(value))
    if isinstance(value, pd.DataFrame):
        return int(value.memory_usage(index=True, deep=True).sum())
    if isinstance(value, np.ndarray):
        return int(value.nbytes)
    if isinstance(value, dict):
        return sum(snapshot_bytes(item, seen) for item in value.values())
    if isinstance(value, (tuple, list)):
        return sum(snapshot_bytes(item, seen) for item in value)
    from dataclasses import is_dataclass, fields
    if is_dataclass(value) and not isinstance(value, type):
        return sum(snapshot_bytes(getattr(value, field.name), seen) for field in fields(value))
    return 128


class WorkspaceCache:
    def __init__(self, budget_bytes=512 * 1024 * 1024, max_entries=24):
        self.budget_bytes = budget_bytes
        self.max_entries = max_entries
        self.entries = OrderedDict()
        self.size_bytes = 0

    def discard(self, path):
        entry = self.entries.pop(path, None)
        if entry:
            self.size_bytes -= entry[1]

    def put(self, path, state):
        self.discard(path)
        size = snapshot_bytes(state)
        if size > self.budget_bytes:
            return
        while self.entries and (self.size_bytes + size > self.budget_bytes
                                or len(self.entries) >= self.max_entries):
            self.discard(next(iter(self.entries)))
        self.entries[path] = (state, size)
        self.size_bytes += size

    def take(self, path):
        entry = self.entries.get(path)
        self.discard(path)
        return entry[0] if entry else None

    def prune(self, paths):
        for path in list(self.entries):
            if path not in paths:
                self.discard(path)

    def clear(self):
        self.entries.clear()
        self.size_bytes = 0
